"""PROTOTYPE bench: model_dump vs lazy _View (PR #3048) vs eager to_plain."""

import timeit

from giskard.checks.core._live_view import unwrap, wrap
from giskard.checks.core._plain_view import to_plain
from giskard.checks.core.extraction import _parse_cached
from giskard.checks.core.interaction import Interaction, Trace

for n in (3, 50, 500):
    t = Trace[str, str](
        interactions=[
            Interaction(
                inputs=f"q{i}" * 20,
                outputs=f"a{i}" * 20,
                metadata={"k": list(range(10))},
            )
            for i in range(n)
        ]
    )
    p = _parse_cached("trace.last.outputs")
    r = {
        "model_dump": lambda: p.find({"trace": t.model_dump()}),
        "lazy View ": lambda: [unwrap(m.value) for m in p.find({"trace": wrap(t)})],
        "to_plain  ": lambda: p.find({"trace": to_plain(t)}),
    }
    print(f"{n:>4} interactions, key=trace.last.outputs")
    for k, f in r.items():
        print(f"   {k}: {timeit.timeit(f, number=200) / 200 * 1e3:7.3f} ms")
