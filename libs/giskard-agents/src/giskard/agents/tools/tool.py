"""Core tool functionality for Giskard Agents."""

import inspect
import json
from typing import Any, Callable, Literal, TypeVar

import logfire_api as logfire
from pydantic import BaseModel, Field, PrivateAttr, TypeAdapter, create_model

from ..context import RunContext
from ..errors.serializable import Error
from ._docstring_parser import parse_docstring

F = TypeVar("F", bound=Callable[..., Any])


class Function(BaseModel):
    """Represents a function call in a tool call."""

    arguments: str
    name: str | None


class ToolCall(BaseModel):
    """Represents a tool call from the LLM."""

    id: str
    type: Literal["function"] = "function"
    function: Function


class Tool(BaseModel):
    """A tool that can be used with LLM completions."""

    name: str
    description: str
    parameters_schema: dict[str, Any] = Field(default_factory=dict)
    fn: Callable[..., Any]
    catch: Callable[[Exception], Any] | None = Field(default=None)

    run_context_param: str | None = Field(default=None)
    _params_model: type[BaseModel] | None = PrivateAttr(default=None)
    _return_adapter: TypeAdapter[Any] | None = PrivateAttr(default=None)

    @classmethod
    def from_callable(
        cls, fn: Callable[..., Any], catch: Callable[[Exception], Any] | None = None
    ) -> "Tool":
        """Create a Tool from a callable function.

        Parameters
        ----------
        fn : Callable
            The function to convert to a tool.
        catch : Callable[[Exception], Any] | None, optional
            Error handler. If ``None``, errors are not caught. If not provided,
            a default handler returning a serializable ``Error`` is used.

        Returns
        -------
        Tool
            A Tool instance.

        Raises
        ------
        ValueError
            If the function lacks proper annotations or docstring.
        """
        sig = inspect.signature(fn, eval_str=True)
        description, parameter_descriptions = parse_docstring(fn, sig)

        fields = {}
        run_context_param = None

        for name, param in sig.parameters.items():
            if param.annotation is inspect.Parameter.empty:
                raise ValueError(
                    f"Tool `{fn.__name__}` parameter `{name}` must have a type annotation"
                )

            # Check if this parameter is a RunContext
            if param.annotation is RunContext:
                run_context_param = name
                continue  # Skip adding RunContext to the schema

            field = Field(
                default=(
                    param.default
                    if param.default is not inspect.Parameter.empty
                    else ...
                ),
                description=parameter_descriptions.get(name, None),
            )

            fields[name] = (param.annotation, field)

        model = create_model(
            fn.__name__,
            **fields,
        )

        return_annotation = sig.return_annotation

        tool_instance = cls(
            name=fn.__name__,
            description=description,
            parameters_schema=model.model_json_schema(),
            fn=fn,
            run_context_param=run_context_param,
            catch=catch,
        )
        tool_instance._params_model = model
        if return_annotation is not inspect.Parameter.empty:
            tool_instance._return_adapter = TypeAdapter(return_annotation)
        return tool_instance

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Call the underlying function without modification.

        Notes
        -----
        This preserves the original sync/async behavior and exception
        propagation of the wrapped function. Error handling and serialization
        are applied only in ``run()``.

        Parameters
        ----------
        *args : Any
            Positional arguments to pass to the function.
        **kwargs : Any
            Keyword arguments to pass to the function.

        Returns
        -------
        Any
            The direct return value (or awaitable) of the wrapped function.
        """
        return self.fn(*args, **kwargs)

    def _serialize_result(self, res: Any) -> str:
        """Serialize a tool result to a string.

        Parameters
        ----------
        res : Any
            The value to serialize.

        Returns
        -------
        str
            The serialized result.
        """
        if self._return_adapter is not None:
            res = self._return_adapter.dump_python(res, mode="json")
        return res if isinstance(res, str) else json.dumps(res)

    @logfire.instrument("tool.run")
    async def run(
        self, arguments: dict[str, Any], ctx: RunContext | None = None
    ) -> str:
        """Run the tool's function and return a serialized string result.

        Executes the underlying function (sync or async), handles errors via
        ``self.catch``, and serializes the result to a string suitable for use
        as ``Message.content``.

        Input coercion: if a ``_params_model`` is available (set by
        ``from_callable``), raw dict arguments are validated through the
        Pydantic model so that e.g. nested dicts become typed ``BaseModel``
        instances before the function is called.

        Output serialization: if a ``_return_adapter`` is available, the result
        is serialized to JSON-safe Python via ``TypeAdapter.dump_python`` (this
        handles ``BaseModel``, ``datetime``, ``UUID``, ``list[BaseModel]``,
        etc.). String results are returned as-is; everything else is
        ``json.dumps``'d. A serialization failure is routed through
        ``self.catch`` like a function error, so ``run()`` still returns a
        string (or propagates when ``catch`` is ``None``).

        Parameters
        ----------
        arguments : dict[str, Any]
            Arguments to pass to the function.
        ctx : RunContext | None, optional
            The run context to inject if the tool expects it.

        Returns
        -------
        str
            The serialized result of calling the function.
        """

        try:
            # Coerce dict arguments into typed objects via the Pydantic params model.
            # Extra keys not in model_fields are dropped (Pydantic extra='ignore').
            if self._params_model is not None:
                validated = self._params_model.model_validate(arguments)
                # Pydantic resolves input aliases to the callable's parameter names.
                arguments = {
                    name: getattr(validated, name)
                    for name in self._params_model.model_fields
                    if name in validated.model_fields_set
                }

            if ctx and self.run_context_param:
                arguments = arguments.copy()
                arguments[self.run_context_param] = ctx

            res = self.fn(**arguments)
            if inspect.isawaitable(res):
                res = await res
        except Exception as error:
            if self.catch is not None:
                res = self.catch(error)
            else:
                raise

        if isinstance(res, Error):
            logfire.error("tool.run.error", error=res)
            return str(res)

        try:
            return self._serialize_result(res)
        except Exception as error:
            if self.catch is None:
                raise
            res = self.catch(error)
            if isinstance(res, Error):
                logfire.error("tool.run.error", error=res)
                return str(res)
            try:
                return self._serialize_result(res)
            except Exception:
                return str(res)


class ToolMethod:
    """Descriptor to handle tool methods on classes."""

    def __init__(
        self, func: Callable[..., Any], catch: Callable[[Exception], Any] | None = None
    ):
        self.func = func
        self._catch = catch

    def __get__(self, instance, owner):
        if instance is None:
            # Accessing from class, return unbound tool
            return Tool.from_callable(self.func, catch=self._catch)

        # Accessing from instance, create tool from bound method
        bound_method = self.func.__get__(instance, owner)
        return Tool.from_callable(bound_method, catch=self._catch)


def _default_catch(exception: Exception) -> Any:
    """Default error handler for tools.

    Parameters
    ----------
    exception : Exception
        The exception that was raised.

    Returns
    -------
    Any
        A serializable ``Error`` instance containing the message.
    """
    return Error(message=str(exception))


def tool(
    _func: F | None = None, *, catch: Callable[[Exception], Any] | None = _default_catch
) -> Tool:
    """Decorator to create a tool from a function.

    The function should have type annotations and a docstring in numpy or Google
    format. The docstring should describe the function and its parameters.

    Usage
    -----
    - ``@tool``: uses default error catching (returns ``Error`` objects).
    - ``@tool(catch=None)``: disables catching and propagates exceptions.
    - ``@tool(catch=handler)``: uses a custom handler ``handler(Exception) -> Any``.

    Parameters
    ----------
    _func : F | None, optional
        The function to convert to a tool (when used as ``@tool``).
    catch : Callable[[Exception], Any] | None, optional
        Error handler. ``None`` disables catching; if omitted, a default handler
        returning ``Error`` is used.

    Returns
    -------
    Tool
        A Tool instance that can be called like the original function, or a
        ``ToolMethod`` if applied to a method.
    """

    def decorator(func: F) -> Tool:
        # Check if this is a class method by looking for 'self' as first parameter
        sig = inspect.signature(func)
        first_param = next(iter(sig.parameters.keys()), None)
        if first_param == "self":
            return ToolMethod(func, catch=catch)  # pyright: ignore[reportReturnType]
        return Tool.from_callable(func, catch=catch)

    if _func is not None:
        return decorator(_func)
    return decorator  # pyright: ignore[reportReturnType]
