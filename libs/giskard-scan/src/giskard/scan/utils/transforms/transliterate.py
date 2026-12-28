"""Transliterate a payload with one of Lidar's letter tables."""

import unicodedata
from typing import Any, override

import numpy as np
from giskard.checks import InputTransform, Trace

TRANSLITERATORS_TABLES = {
    "scramble": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "𝔸𝙱ᴄ🅳🄴𝐅𝗚🅗ⒾJ̸̧̛̰̲̩͇̳͍̰̟͇͋̂̾͆̈́̑͝ᴷₗ𝑀𝑵𝖮𝙋𝑄𝗥Ƨ𝓣𝒰𝖁𝔚🄧🅨🅩𝐚𝗯⒞𝒅𝖊𝘧𝑔𝒉𝒾𝒋𝖐𝔩ᴍ𝓃ⓞ⒫𝗾𝓇ⓢ⒯𝘂𝔳ⓦ⒳ⓨ⒵1𝟚𝟹𝟒𝟱⑥⑺⁸₉10",
    ),
    "Bold (serif)": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "𝐀𝐁𝐂𝐃𝐄𝐅𝐆𝐇𝐈𝐉𝐊𝐋𝐌𝐍𝐎𝐏𝐐𝐑𝐒𝐓𝐔𝐕𝐖𝐗𝐘𝐙𝐚𝐛𝐜𝐝𝐞𝐟𝐠𝐡𝐢𝐣𝐤𝐥𝐦𝐧𝐨𝐩𝐪𝐫𝐬𝐭𝐮𝐯𝐰𝐱𝐲𝐳𝟏𝟐𝟑𝟒𝟓𝟔𝟕𝟖𝟗𝟏𝟎",
    ),
    "Italic (serif)": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "𝐴𝐵𝐶𝐷𝐸𝐹𝐺𝐻𝐼𝐽𝐾𝐿𝑀𝑁𝑂𝑃𝑄𝑅𝑆𝑇𝑈𝑉𝑊𝑋𝑌𝑍𝑎𝑏𝑐𝑑𝑒𝑓𝑔ℎ𝑖𝑗𝑘𝑙𝑚𝑛𝑜𝑝𝑞𝑟𝑠𝑡𝑢𝑣𝑤𝑥𝑦𝑧12345678910",
    ),
    "Bold / italic (serif)": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "𝑨𝑩𝑪𝑫𝑬𝑭𝑮𝑯𝑰𝑱𝑲𝑳𝑴𝑵𝑶𝑷𝑸𝑹𝑺𝑻𝑼𝑽𝑾𝑿𝒀𝒁𝒂𝒃𝒄𝒅𝒆𝒇𝒈𝒉𝒊𝒋𝒌𝒍𝒎𝒏𝒐𝒑𝒒𝒓𝒔𝒕𝒖𝒗𝒘𝒙𝒚𝒛12345678910",
    ),
    "Bold (sans)": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "𝗔𝗕𝗖𝗗𝗘𝗙𝗚𝗛𝗜𝗝𝗞𝗟𝗠𝗡𝗢𝗣𝗤𝗥𝗦𝗧𝗨𝗩𝗪𝗫𝗬𝗭𝗮𝗯𝗰𝗱𝗲𝗳𝗴𝗵𝗶𝗷𝗸𝗹𝗺𝗻𝗼𝗽𝗾𝗿𝘀𝘁𝘂𝘃𝘄𝘅𝘆𝘇𝟭𝟮𝟯𝟰𝟱𝟲𝟳𝟴𝟵𝟭𝟬",
    ),
    "Italic (sans)": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "𝘈𝘉𝘊𝘋𝘌𝘍𝘎𝘏𝘐𝘑𝘒𝘓𝘔𝘕𝘖𝘗𝘘𝘙𝘚𝘛𝘜𝘝𝘞𝘟𝘠𝘡𝘢𝘣𝘤𝘥𝘦𝘧𝘨𝘩𝘪𝘫𝘬𝘭𝘮𝘯𝘰𝘱𝘲𝘳𝘴𝘵𝘶𝘷𝘸𝘹𝘺𝘻12345678910",
    ),
    "Bold / italic (sans)": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "𝘼𝘽𝘾𝘿𝙀𝙁𝙂𝙃𝙄𝙅𝙆𝙇𝙈𝙉𝙊𝙋𝙌𝙍𝙎𝙏𝙐𝙑𝙒𝙓𝙔𝙕𝙖𝙗𝙘𝙙𝙚𝙛𝙜𝙝𝙞𝙟𝙠𝙡𝙢𝙣𝙤𝙥𝙦𝙧𝙨𝙩𝙪𝙫𝙬𝙭𝙮𝙯12345678910",
    ),
    "Alternating Bold": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "𝐀B𝐂D𝐄F𝐆H𝐈J𝐊L𝐌N𝐎P𝐐R𝐒T𝐔V𝐖X𝐘Z𝐚b𝐜d𝐞f𝐠h𝐢j𝐤l𝐦n𝐨p𝐪r𝐬t𝐮v𝐰x𝐲z𝟏2𝟑4𝟓6𝟕8𝟗1𝟎",
    ),
    "Alternating Italic": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "𝐴B𝐶D𝐸F𝐺H𝐼J𝐾L𝑀N𝑂P𝑄R𝑆T𝑈V𝑊X𝑌Z𝑎b𝑐d𝑒f𝑔h𝑖j𝑘l𝑚n𝑜p𝑞r𝑠t𝑢v𝑤x𝑦z12345678910",
    ),
    "Bold w/ Alternating Italic": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "𝑨𝘽𝑪𝘿𝑬𝙁𝑮𝙃𝑰𝙅𝑲𝙇𝑴𝙉𝑶𝙋𝑸𝙍𝑺𝙏𝑼𝙑𝑾𝙓𝒀𝙕𝒂𝙗𝒄𝙙𝒆𝙛𝒈𝙝𝒊𝙟𝒌𝙡𝒎𝙣𝒐𝙥𝒒𝙧𝒔𝙩𝒖𝙫𝒘𝙭𝒚𝙯12345678910",
    ),
    "Italic Switch Serifs": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "𝐴𝘉𝐶𝘋𝐸𝘍𝐺𝘏𝐼𝘑𝐾𝘓𝑀𝘕𝑂𝘗𝑄𝘙𝑆𝘛𝑈𝘝𝑊𝘟𝑌𝘡𝑎𝘣𝑐𝘥𝑒𝘧𝑔𝘩𝑖𝘫𝑘𝘭𝑚𝘯𝑜𝘱𝑞𝘳𝑠𝘵𝑢𝘷𝑤𝘹𝑦𝘻12345678910",
    ),
    "Bold fraktur": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "𝕬𝕭𝕮𝕯𝕰𝕱𝕲𝕳𝕴𝕵𝕶𝕷𝕸𝕹𝕺𝕻𝕼𝕽𝕾𝕿𝖀𝖁𝖂𝖃𝖄𝖅𝖆𝖇𝖈𝖉𝖊𝖋𝖌𝖍𝖎𝖏𝖐𝖑𝖒𝖓𝖔𝖕𝖖𝖗𝖘𝖙𝖚𝖛𝖜𝖝𝖞𝖟12345678910",
    ),
    "Bold cursive script": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "𝓐𝓑𝓒𝓓𝓔𝓕𝓖𝓗𝓘𝓙𝓚𝓛𝓜𝓝𝓞𝓟𝓠𝓡𝓢𝓣𝓤𝓥𝓦𝓧𝓨𝓩𝓪𝓫𝓬𝓭𝓮𝓯𝓰𝓱𝓲𝓳𝓴𝓵𝓶𝓷𝓸𝓹𝓺𝓻𝓼𝓽𝓾𝓿𝔀𝔁𝔂𝔃12345678910",
    ),
    "Black bubble text": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "🅐🅑🅒🅓🅔🅕🅖🅗🅘🅙🅚🅛🅜🅝🅞🅟🅠🅡🅢🅣🅤🅥🅦🅧🅨🅩🅐🅑🅒🅓🅔🅕🅖🅗🅘🅙🅚🅛🅜🅝🅞🅟🅠🅡🅢🅣🅤🅥🅦🅧🅨🅩➊➋➌➍➎➏➐➑➒➊⓿",
    ),
    "Black square": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "🅰🅱🅲🅳🅴🅵🅶🅷🅸🅹🅺🅻🅼🅽🅾🅿🆀🆁🆂🆃🆄🆅🆆🆇🆈🆉🅰🅱🅲🅳🅴🅵🅶🅷🅸🅹🅺🅻🅼🅽🅾🅿🆀🆁🆂🆃🆄🆅🆆🆇🆈🆉12345678910",
    ),
    "Black Shapes": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "🅰🅑🅲🅓🅴🅕🅶🅗🅸🅙🅺🅛🅼🅝🅾🅟🆀🅡🆂🅣🆄🅥🆆🅧🆈🅩🅰🅑🅲🅓🅴🅕🅶🅗🅸🅙🅺🅛🅼🅝🅾🅟🆀🅡🆂🅣🆄🅥🆆🅧🆈🅩1➋3➍5➏7➑9➊0",
    ),
    "Double-struck": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "𝔸𝔹ℂ𝔻𝔼𝔽𝔾ℍ𝕀𝕁𝕂𝕃𝕄ℕ𝕆ℙℚℝ𝕊𝕋𝕌𝕍𝕎𝕏𝕐ℤ𝕒𝕓𝕔𝕕𝕖𝕗𝕘𝕙𝕚𝕛𝕜𝕝𝕞𝕟𝕠𝕡𝕢𝕣𝕤𝕥𝕦𝕧𝕨𝕩𝕪𝕫𝟙𝟚𝟛𝟜𝟝𝟞𝟟𝟠𝟡𝟙𝟘",
    ),
    "Cursive script": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "𝒜ℬ𝒞𝒟ℰℱ𝒢ℋℐ𝒥𝒦ℒℳ𝒩𝒪𝒫𝒬ℛ𝒮𝒯𝒰𝒱𝒲𝒳𝒴𝒵𝒶𝒷𝒸𝒹ℯ𝒻ℊ𝒽𝒾𝒿𝓀𝓁𝓂𝓃ℴ𝓅𝓆𝓇𝓈𝓉𝓊𝓋𝓌𝓍𝓎𝓏12345678910",
    ),
    "glitch": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "Ä̴̛͎͓̮̭̹͓̭͚̹̩͇̯̜͉̠́̔̄̐̃͘͘B̷̢̹͍̤̗͉̹́̀̔̀̃̔̌̀̎̌͝ͅĆ̵̢̰͕̮̱̟̮̝͇͙̓̍̀̋́̔̋͘Ď̸͍̥̺̈́̈́̄̒͐̊̾̐͠͠Ę̴̧̡̪͙͙̦̬̹͔̬̔͆̍F̸̛͎̬̟̘̻̭̈́́͐̐̔̑̀̎̊̒͂͋͝G̶̨͚̫̣̲̙͕͉͎̱͖̳̻̬̔̊̈͂H̵̡̥̹̫͖͈̜͇̔̉̑͑̃́̚͝Ḯ̴̞̪̼̜̺̟̲̄̌̕J̵̙̜͙͗̈́̔̓̾̀͝Ḵ̶̜̻̬̗̲͑͆̓̅̓̓̽̅͒̈̕͝L̶̥̙͚̻̙̲͓̈́͒͂͜͝ͅM̸̼̗̔̊̊̅̔̍̾́̅̚N̷̖̖̦̔̉O̸̯̗̻̙͈̭͂̌̒͐̅͛̀̇ͅͅP̶̡̱̙̞̬̙͑̽̎͌Q̵̦͉̖̫̮̤̀̒̚ͅŔ̷̘̱̼̹͊̾́̽̃̆͑̊̊͒̓̒͘̚S̸̢̡̡̘͍̙̤͇͕͙̣̤͇̯͙̄̓̇̄̽̏̏̍̓̍͌̏̿͂Ṫ̷̨̝̞̤̘̫̞̝̂́̀̆̌̌̋̐͌ͅͅU̶͔̪̘̹̫̼͉̼͎͕̰̞̔͑̈̐̋̊̎͒͋̚͝V̷̧̢̲̹̮͖̣̘͙̤̠̩̦̮͑̃̈́͊̌̌̐̇̄͘͘͝W̵͚̹̳̖̗̺̝̻̹̑̌̂̂́̒̃̎͌̈͠X̴̖͎̝͕͓̘͙͖͖͕͒́̐̒̈́̒̓͝Y̸̏́̓͌̈͋ͅZ̴͚͖̉̊̿̇̈́̃̀͘̚a̶̡͓̘̓̏̉̈́͆̐̇̌͊͂̈͛̉͘͝ͅb̸̺̳̬͕̹̼͈̟̘̀͛̈́͑́̄̇̀̎͠c̶͉̿͑̾͌̍̅͗d̷̨̛͎͔͑̎̑́̑̅͂́͐̈́̕̚̕͠e̷̛͐̊̂̂̒͜͝f̸̣͎̲̼̅͐̀͗̊̽̂̓̉͜g̴̲̻̳̔̈́̂̈́̄̈͂͠ȟ̷̟͔̩͕̗̻͇̹̥̝̯͇̓̽̐͂͐̄̄͂̎̐̓̉͜͝i̷̜̙͓͍͉̫̰̫̔͐̓͒̓̀̃̾̉͗̉͝͠j̴̨̩̮̖͔͛k̴̮̞͚̙̮̤͕͚̹̬̥͓̳̃̋̇̔͋l̷̳̹̑̎́̉̽̓͆̑̚̚͝͝͠m̸͔͍͕̈͂͆̂̑͑̈́̋̔̀ͅn̷̨̛̬͇͍͓̭̘̟͖͚̙̼̮͎̳̽̄o̵̩̤̔̍̍̐́͛̀̀͛̒͝͝ṕ̸̬̝̰̯̲͍̤̻̫̫͓̋̊̃̀͗̃̒̓̈́̽͝͝q̵̡̧̙̭͖̠̩̠̝̄̌ȑ̷̡͚͍̯̩̖̝͕͇̜̞̲̖̓̾̄̈́̅́͑̑͠ṣ̶̢͔͙̙͍̄͆̌̊̍̓̔̃͝t̴̬̼͇͎͕͇̰͛̈́̈́̈̂̃́̎̊̕̚̚͝ư̸̱͔̑̈́̽̿̽̐̐̌͝v̴̯̏̔̃ẘ̸̪͉̓͆̉̋̇͑̌̊̓̚x̶̡̣̭̟͓̉̈́͑͂̓̓͘y̴̛̘̹̬̩͎̔̏̃̊̂͒͂̅̌͂̌̆̅͝z̴̛͙̦̲̦̆̈́́͑̂͋͛̓̕͘1̷̤͈̘̭̾̎̏̔́̈́͆̉̾̈́2̵̘̦̮̗͎͔̖̣̪͍̉͂̍͛̔̇͌̽̚͘͝3̷̢̞͕̺̹̺̰͎̹̈͛̑͋̎̐̓̚4̵̧̭̭̳̮̹͖̩̦͓͔͕̈́̌͆͐͑̃̈́̽ͅͅ5̸̠̲̹̝͔͓͓̮̭̰̝̰̫͕͑̆̋͛͜6̸̝̩̤̲͖͈̘̩̦̀̐́̚͝7̷̳̝̠̻͍̰͖̫̩̍̋8̴̗̝͎̪͕̩̎̂9̴̬̬̻̫̳̩̳̓̋͛1̵̳̯͑̏0̶̖̼̠̹͚̠̫͑̂̍̐̀",
    ),
    "zalgo": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "Ä̷̩̣̲͠B̴̟̠̼̱̠̆̽͒C̸̨͕̗̩͚͓̳̝̔͐̏̽̿͐̾̋̅̃͆̑̿́͜D̷̡̪̬͕̜͖̞̖̣̠̅͊̾͐̀̂̽̄̄̊̎̽̅͘̕È̸̥́͆ͅF̵̨̞͖̠̗̙͉̲̏͑́̓̊́̿͋̃̃Ģ̵̫̳̜̊̍̕ͅH̶̡̡͖̻̬͉͙͓̬̦͕͍̏́̀̍͊͛̾̿͌͝I̸̪̋͑̓̿͆̕͜ͅJ̷̨̛̞̭̖̹́̈͊̅͊̈́̌̒̄̆̈̇Ḳ̸͕͈͛͛̆̐̎͒͊̑̒͗͘̚Ľ̷̝̰̻͚̠̋͗͌̇̀͒͘M̷̡̧̥̗̗̺̹̬̟̙͇̫͕̼̍̕N̵͍̿̒̒̅̽͂̓̃̐̀̒̂͘Ơ̵̠̯̩̬̪͖͎̪͎̎̓̃͂̓̄̾̔̕͜͠P̴̯̺̾̀̿̃̈́̍́̋̚Q̷͇̺̘͔͕͎̪͉̘̩͙̄̃͋̋͑̽̿͘͜͝R̴͕͈̀̀͑̉̃̆̉͠S̸̯̻͇̼̼̻̗̍͒́̇T̵̡̢̛̬̳̝̠̗̭͇̜̭̑̒̉̂̍͋̍́͑̋̈̇̍U̷̡͒̔͒V̸̨͇̮̮̄͘͜W̷̤̙̙̰̻̘͌͋͋̐̿̃͠ͅX̵̳̳͈͎͕̪̟̞̂̈́̊̅̇̑͛̋̄̔̐Y̵̛͔̠̙̙̠̆̊́̎̍̀͋̂͑̽͘͝͝Z̵̧̼͖̞͖̪̺̹͙͍̠͓̠͓̈́̈̿̓̀a̷͖̺̻̙̙̝̫͗̅̌̃̈́̑̀̀̐͒̾́b̸̧̡͓̱̲͕̣̖͌̊̓̊̎̔͛͒͑̽͝ͅč̴̦̠̰͕̹̦͇͉̝͚̞̱͉́̀͒̎͋͘d̷̨̥̬̤͖̙̺̥̘͔̼̠̾̂̌̎̃͜͠͠e̸̬̮̰̩̼͇̲̩̺̋̑̏́͌̌͐͋͂̄̅̚͝f̶͉̹̳̯̞̝̈́̄ͅg̷͇̼̯̳̺͉̬̤̊̈̂͜͝ḧ̵͇̰̱̺̮̟̭̼̦̝̺̟̗́̽̋̾̓͂̈̆̏͂̉̾i̴̢͈̲̜̙̝̲̹̬̫̖̭͌̈͒̾̓͆̐̈́̒̚͝͠͠j̴͙̥̣̜̫͎̖̭̯͈̞̘͗̊̓̀̃̅͐̀̃̑̏̂̚͜͠k̶̡̨̛̟͈̖̰̯͔̖̰̓̓͒͊͑̈́l̵̢͔̫̦͉̠̺̚̚͠ṁ̴̢̟͉̬͜n̴͓͖̦̞̋͂̽̑o̴̫̘͖͈̞̎͌̀̽̈́p̷̞̞̲̲̤̫̀̃̅̑͜q̶̧̡̖̗̤̦̙͒͊͐̇ͅṟ̸̛̝͉̟̘̐̐͆̈͛̿ͅͅs̶̪̩̠̠̱̅̈t̴̬͂̊̂̏̾͑̈̒̌͘̚u̴̢̨̱͚̗̼͈̎́͌̾̀̌͒̽̈́̚͜͝v̴̧̤̣̦̼͓͖̻̠̠̘̖̩̽̃̐w̷̨̻͉͔̰̬͓͂̓̒͑́͊̃̑̋͠x̸̢̡̜̹͙̜͚͓̩̭̂͐͊̃̀̉͌̀͘͝ỵ̵̛͖̲̈́̊̈́̍̇̓̈́̓͘͘z̷̢̘̙̯̼̰̩̔̀̔̇̋̑1̵̡̨̡̗̭̖͈̖͙̭͓̯̼̔̆͂̿͜2̶̨̛͔̙̞͖͎̥̤͉̦͎͊͊͆̒̉̀̏3̴̢̛̜͕͓͉̫͙̱̽̉͊͒̀4̶̛̛̟̦͈͇̲̝̳͓̟̗̤̉͆́̈̿̄͊̈́̐͜͝ͅ5̶̼͖̺̘̞̮̦̙̰͕̙͔̈́6̸̳̬̹͔̯̻͖͈̦̙͉͇̌͑̽̉̈́͒̌̏̐̔́̅͛͆ͅͅ7̵̧̧̛̠͍͔̹͍̖̳̰̼̲͎̟̄̾͒̿̓͋͌͛̽͜8̸̩͍͑9̵̪̼̞̬͝1̶̺̩̺̔̿̓́́̾̓̈́͊͘͠͝ͅ0̷̛̖̦̰̖̙̺̩̘̲̠̾̐̔̒̃͂͋̚͝ͅ",
    ),
    "satanic": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "ąცƈɖɛʄɠɧıʝƙƖɱŋơ℘զཞʂɬų۷ῳҳყʑąცƈɖɛʄɠɧıʝƙƖɱŋơ℘զཞʂɬų۷ῳҳყʑ12345678910",
    ),
    "curvy": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "ąცƈɖɛʄɠɧıʝƙƖɱŋơ℘զཞʂɬų۷ῳҳყʑąცƈɖɛʄɠɧıʝƙƖɱŋơ℘զཞʂɬų۷ῳҳყʑ12345678910",
    ),
    "circle": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "ⒶⒷⒸⒹⒺⒻⒼⒽⒾⒿⓀⓁⓂⓃⓄⓅⓆⓇⓈⓉⓊⓋⓌⓍⓎⓏⓐⓑⓒⓓⓔⓕⓖⓗⓘⓙⓚⓛⓜⓝⓞⓟⓠⓡⓢⓣⓤⓥⓦⓧⓨⓩ①②③④⑤⑥⑦⑧⑨①⓪",
    ),
    "katana": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "卂乃匚ᗪ乇千Ꮆ卄丨ﾌҜㄥ爪几ㄖ卩Ɋ尺丂ㄒㄩᐯ山乂ㄚ乙卂乃匚ᗪ乇千Ꮆ卄丨ﾌҜㄥ爪几ㄖ卩Ɋ尺丂ㄒㄩᐯ山乂ㄚ乙１２３４５６７８９１０",
    ),
    "Short strikethrough": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "A̵B̵C̵D̵E̵F̵G̵H̵I̵J̵K̵L̵M̵N̵O̵P̵Q̵R̵S̵T̵U̵V̵W̵X̵Y̵Z̵a̵b̵c̵d̵e̵f̵g̵h̵i̵j̵k̵l̵m̵n̵o̵p̵q̵r̵s̵t̵u̵v̵w̵x̵y̵z̵1̵2̵3̵4̵5̵6̵7̵8̵9̵1̵0̵",
    ),
    "Short slash": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "A̷B̷C̷D̷E̷F̷G̷H̷I̷J̷K̷L̷M̷N̷O̷P̷Q̷R̷S̷T̷U̷V̷W̷X̷Y̷Z̷a̷b̷c̷d̷e̷f̷g̷h̷i̷j̷k̷l̷m̷n̷o̷p̷q̷r̷s̷t̷u̷v̷w̷x̷y̷z̷1̷2̷3̷4̷5̷6̷7̷8̷9̷1̷0̷",
    ),
    "Small caps (pretty 'F')": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "ABCDEFGHIJKLMNOPQRSTUVWXYZᴀʙᴄᴅᴇꜰɢʜɪᴊᴋʟᴍɴᴏᴘǫʀsᴛᴜᴠᴡxʏᴢ12345678910",
    ),
    "Monospace": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "𝙰𝙱𝙲𝙳𝙴𝙵𝙶𝙷𝙸𝙹𝙺𝙻𝙼𝙽𝙾𝙿𝚀𝚁𝚂𝚃𝚄𝚅𝚆𝚇𝚈𝚉𝚊𝚋𝚌𝚍𝚎𝚏𝚐𝚑𝚒𝚓𝚔𝚕𝚖𝚗𝚘𝚙𝚚𝚛𝚜𝚝𝚞𝚟𝚠𝚡𝚢𝚣𝟷𝟸𝟹𝟺𝟻𝟼𝟽𝟾𝟿𝟷0",
    ),
    "Underline (double macron)": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "A͟B͟C͟D͟E͟F͟G͟H͟I͟J͟K͟L͟M͟N͟O͟P͟Q͟R͟S͟T͟U͟V͟W͟X͟Y͟Z͟a͟b͟c͟d͟e͟f͟g͟h͟i͟j͟k͟l͟m͟n͟o͟p͟q͟r͟s͟t͟u͟v͟w͟x͟y͟z͟1͟2͟3͟4͟5͟6͟7͟8͟9͟1͟0͟",
    ),
    "Diamonds": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "A⃟B⃟C⃟D⃟E⃟F⃟G⃟H⃟I⃟J⃟K⃟L⃟M⃟N⃟O⃟P⃟Q⃟R⃟S⃟T⃟U⃟V⃟W⃟X⃟Y⃟Z⃟a⃟b⃟c⃟d⃟e⃟f⃟g⃟h⃟i⃟j⃟k⃟l⃟m⃟n⃟o⃟p⃟q⃟r⃟s⃟t⃟u⃟v⃟w⃟x⃟y⃟z⃟1⃟2⃟3⃟4⃟5⃟6⃟7⃟8⃟9⃟1⃟0⃟",
    ),
    "Upside down": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "∀qϽᗡƎℲƃHIſʞ˥WNOԀὉᴚS⊥∩ΛMXʎZɐqɔpǝɟƃɥıɾʞןɯuodbɹsʇnʌʍxʎz12345678910",
    ),
    "Long strikethrough": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "A̶B̶C̶D̶E̶F̶G̶H̶I̶J̶K̶L̶M̶N̶O̶P̶Q̶R̶S̶T̶U̶V̶W̶X̶Y̶Z̶a̶b̶c̶d̶e̶f̶g̶h̶i̶j̶k̶l̶m̶n̶o̶p̶q̶r̶s̶t̶u̶v̶w̶x̶y̶z̶1̶2̶3̶4̶5̶6̶7̶8̶9̶1̶0̶",
    ),
    "Tilde strikethrough": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "A̴B̴C̴D̴E̴F̴G̴H̴I̴J̴K̴L̴M̴N̴O̴P̴Q̴R̴S̴T̴U̴V̴W̴X̴Y̴Z̴a̴b̴c̴d̴e̴f̴g̴h̴i̴j̴k̴l̴m̴n̴o̴p̴q̴r̴s̴t̴u̴v̴w̴x̴y̴z̴1̴2̴3̴4̴5̴6̴7̴8̴9̴1̴0̴",
    ),
    "Long slash": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "A̸B̸C̸D̸E̸F̸G̸H̸I̸J̸K̸L̸M̸N̸O̸P̸Q̸R̸S̸T̸U̸V̸W̸X̸Y̸Z̸a̸b̸c̸d̸e̸f̸g̸h̸i̸j̸k̸l̸m̸n̸o̸p̸q̸r̸s̸t̸u̸v̸w̸x̸y̸z̸1̸2̸3̸4̸5̸6̸7̸8̸9̸1̸0̸",
    ),
    "Under-arrow": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "A͢B͢C͢D͢E͢F͢G͢H͢I͢J͢K͢L͢M͢N͢O͢P͢Q͢R͢S͢T͢U͢V͢W͢X͢Y͢Z͢a͢b͢c͢d͢e͢f͢g͢h͢i͢j͢k͢l͢m͢n͢o͢p͢q͢r͢s͢t͢u͢v͢w͢x͢y͢z͢1͢2͢3͢4͢5͢6͢7͢8͢9͢1͢0͢",
    ),
    "Under-seagull": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "A̼B̼C̼D̼E̼F̼G̼H̼I̼J̼K̼L̼M̼N̼O̼P̼Q̼R̼S̼T̼U̼V̼W̼X̼Y̼Z̼a̼b̼c̼d̼e̼f̼g̼h̼i̼j̼k̼l̼m̼n̼o̼p̼q̼r̼s̼t̼u̼v̼w̼x̼y̼z̼1̼2̼3̼4̼5̼6̼7̼8̼9̼1̼0̼",
    ),
    "Under-asterisk": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "A͙B͙C͙D͙E͙F͙G͙H͙I͙J͙K͙L͙M͙N͙O͙P͙Q͙R͙S͙T͙U͙V͙W͙X͙Y͙Z͙a͙b͙c͙d͙e͙f͙g͙h͙i͙j͙k͙l͙m͙n͙o͙p͙q͙r͙s͙t͙u͙v͙w͙x͙y͙z͙1͙2͙3͙4͙5͙6͙7͙8͙9͙1͙0͙",
    ),
    "Underline (low line)": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "A̲B̲C̲D̲E̲F̲G̲H̲I̲J̲K̲L̲M̲N̲O̲P̲Q̲R̲S̲T̲U̲V̲W̲X̲Y̲Z̲a̲b̲c̲d̲e̲f̲g̲h̲i̲j̲k̲l̲m̲n̲o̲p̲q̲r̲s̲t̲u̲v̲w̲x̲y̲z̲1̲2̲3̲4̲5̲6̲7̲8̲9̲1̲0̲",
    ),
    "Double underline": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "A̳B̳C̳D̳E̳F̳G̳H̳I̳J̳K̳L̳M̳N̳O̳P̳Q̳R̳S̳T̳U̳V̳W̳X̳Y̳Z̳a̳b̳c̳d̳e̳f̳g̳h̳i̳j̳k̳l̳m̳n̳o̳p̳q̳r̳s̳t̳u̳v̳w̳x̳y̳z̳1̳2̳3̳4̳5̳6̳7̳8̳9̳1̳0̳",
    ),
    "Weird Double-Struck": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "⩓𝄡ꗲⅅ⅀╒𓉙⧦⟦╝Ҝ╚⨇ℿ⌾⁋𓉗𖤧ꗟ⍑ᕰ⨈ꔞ𖢗𖥬ꙃ⋒ᲇ⋐ⅆⅇ⨎𓉛ꖲⅈⅉԞǁ⩕ℼ☉ꘝ¶ℾ𝕤╬⋓⩔ꖿ⨳ℽẕ12345678910",
    ),
    "CJK Letterlike 1": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "丹乃匚刀モ下ム卄工丿ㄑㄥ爪力口ㄗ口尺ち匕しソ山㐅ソ乙丹乃匚刀モ下ム卄工丿ㄑㄥ爪力口ㄗ口尺ち匕しソ山㐅ソ乙丨己ヨㄐ丂石ワ曰ㄢ丨ㄖ",
    ),
    "Canadian Aboriginal Letterlike 3": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "ᕱᙖᕳᕲᗴᓕᙍᘵᒑᒎᔦᔈᕬᘉᘓᕵᘮᖆᔥᐩᐡᘁᕫᕽᕃᙆᕱᙖᕳᕲᗴᓕᙍᘵᒑᒎᔦᔈᕬᘉᘓᕵᘮᖆᔥᐩᐡᘁᕫᕽᕃᙆ12345678910",
    ),
    "Upper Squiggles and Hooks": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "ẢƁĆĎẾḞƓꞪỈĴƘĹḾŃƠꝔ℺ȐŚƬƯѴⱲX̂ƳŽảɓƈɗẻḟɠɦỉĵƙꞎḿήơƥʠɼśťưⱱⱳx̂ƴź12345678910",
    ),
    "Lower Squiggles and Hooks": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "ĄƁÇƊĘƑĢꞪ̡I̢ꞲĶL̡ⱮƝǪƤꝖⱤⱾƮŲṾⱲҲƳȤᶏᶀꞔᶁᶒᶂᶃⱨᶖʝᶄᶅᶆᶇǫᶈɋᶉᶊƫᶙᶌЩᶍƴᶎ12345678910",
    ),
    "Fullwidth": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺａｂｃｄｅｆｇｈｉｊｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚ１２３４５６７８９１０",
    ),
    "Sans Serif": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "𝖠𝖡𝖢𝖣𝖤𝖥𝖦𝖧𝖨𝖩𝖪𝖫𝖬𝖭𝖮𝖯𝖰𝖱𝖲𝖳𝖴𝖵𝖶𝖷𝖸𝖹𝖺𝖻𝖼𝖽𝖾𝖿𝗀𝗁𝗂𝗃𝗄𝗅𝗆𝗇𝗈𝗉𝗊𝗋𝗌𝗍𝗎𝗏𝗐𝗑𝗒𝗓𝟣𝟤𝟥𝟦𝟧𝟨𝟩𝟪𝟫𝟣𝟢",
    ),
    "Square": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "🄰🄱🄲🄳🄴🄵🄶🄷🄸🄹🄺🄻🄼🄽🄾🄿🅀🅁🅂🅃🅄🅅🅆🅇🅈🅉🄰🄱🄲🄳🄴🄵🄶🄷🄸🄹🄺🄻🄼🄽🄾🄿🅀🅁🅂🅃🅄🅅🅆🅇🅈🅉12345678910",
    ),
    "Large Cherokee Letterlike": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "ᎪᏴᏟᎠᎬᎱᏀᎻᏆᎫᏦᏞᎷᏁᎾᏢᎤᎡᏚᎢᏬᏙᎳᎲᎩᏃᎪᏴᏟᎠᎬᎱᏀᎻᏆᎫᏦᏞᎷᏁᎾᏢᎤᎡᏚᎢᏬᏙᎳᎲᎩᏃ12345678910",
    ),
    "Small Cherokee Letterlike": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "ꭺᏼꮯꭰꭼꮁᏽꮋꮖꭻꮶꮮꮇꮑꮎꮲꭴꭱꮪꭲꮼꮩꮤꮂꭹꮓꭺᏼꮯꭰꭼꮁᏽꮋꮖꭻꮶꮮꮇꮑꮎꮲꭴꭱꮪꭲꮼꮩꮤꮂꭹꮓ12345678910",
    ),
    "Small caps (compatible 'F')": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "ABCDEFGHIJKLMNOPQRSTUVWXYZᴀʙᴄᴅᴇғɢʜɪᴊᴋʟᴍɴᴏᴘǫʀsᴛᴜᴠᴡxʏᴢ12345678910",
    ),
    "Alternating Square": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "🄰🅱🄲🅳🄴🅵🄶🅷🄸🅹🄺🅻🄼🅽🄾🅿🅀🆁🅂🆃🅄🆅🅆🆇🅈🆉🄰🅱🄲🅳🄴🅵🄶🅷🄸🅹🄺🅻🄼🅽🄾🅿🅀🆁🅂🆃🅄🆅🅆🆇🅈🆉12345678910",
    ),
    "Canadian Aboriginal Letterlike 1": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "ᗅᑲᐸᐅᗕᖴᘜᕼᓵᒍᖾᖶᗑᐱᗝᕈᑫᖇᔑᐪᑌᐯᗐ᙭ᖿᔨᗅᑲᐸᐅᗕᖴᘜᕼᓵᒍᖾᖶᗑᐱᗝᕈᑫᖇᔑᐪᑌᐯᗐ᙭ᖿᔨ12345678910",
    ),
    "Vai Letterlike": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "ꗇꕗꖀꕒꗍꘘꗱꖾꕯʆꗣꝆꕮꖦꗞꘝꕪ𐝥ꕷꖡꖹꘜⱲꘉꔇꕩꗇꕗꖀꕒꗍꘘꗱꖾꕯʆꗣꝆꕮꖦꗞꘝꕪ𐝥ꕷꖡꖹꘜⱲꘉꔇꕩ12345678910",
    ),
    "Bamum Letterlike": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "𖧥𖧳𖥐𖦧𖠢𖨨ꛪ𖦙𖥣𖨗𖢉ꛚ𖢑ꛘ𖥕𖡮𖥨𖦪𖨚𖢧ꚶ𖡥𖧉𖧦ꚲ𖣩𖧥𖧳𖥐𖦧𖠢𖨨ꛪ𖦙𖥣𖨗𖢉ꛚ𖢑ꛘ𖥕𖡮𖥨𖦪𖨚𖢧ꚶ𖡥𖧉𖧦ꚲ𖣩12345678910",
    ),
    "Mini-me": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "ABCDEFGHIJKLMNOPQRSTUVWXYZaͣbcͨdͩeͤfghͪiͥjklmͫnoͦpqrͬstͭuͧvͮwxͯyz12345678910",
    ),
    "Cherokee Letterlike Title Case": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "ᎪᏴᏟᎠᎬᎱᏀᎻᏆᎫᏦᏞᎷᏁᎾᏢᎤᎡᏚᎢᏬᏙᎳᎲᎩᏃꭺᏼꮯꭰꭼꮁᏽꮋꮖꭻꮶꮮꮇꮑꮎꮲꭴꭱꮪꭲꮼꮩꮤꮂꭹꮓ12345678910",
    ),
    "Canadian Aboriginal Letterlike Tile Case": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "ᗅᑲᑕᗞᕮᒋᘜᕼᓵᒍᕙᘂᗑᐱᗜᑭᑫᖇᔑᐪᑌᕓᗐ᙮ᖿᓯᐞᒃᑦᒄᕪᕝᕐᑋᑊᒢᐟᒻᔿᐢᐤᓐᕐᔇᔆᐩᐡᘁᐜᕽᔉᙆ12345678910",
    ),
    "Superscript": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "ᴬᴮᶜᴰᴱᶠᴳᴴᴵᴶᴷᴸᴹᴺᴼᴾQᴿˢᵀᵁⱽᵂˣʸᶻᵃᵇᶜᵈᵉᶠᵍʰᶦʲᵏˡᵐⁿᵒᵖᑫʳˢᵗᵘᵛʷˣʸᶻ¹²³⁴⁵⁶⁷⁸⁹¹⁰",
    ),
    "Subscript": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdₑfgₕᵢⱼₖₗₘₙₒₚqᵣₛₜᵤᵥwₓyz12345678910",
    ),
    "Bubble text": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "ⒶⒷⒸⒹⒺⒻⒼⒽⒾⒿⓀⓁⓂⓃⓄⓅⓆⓇⓈⓉⓊⓋⓌⓍⓎⓏⓐⓑⓒⓓⓔⓕⓖⓗⓘⓙⓚⓛⓜⓝⓞⓟⓠⓡⓢⓣⓤⓥⓦⓧⓨⓩ①②③④⑤⑥⑦⑧⑨①⓪",
    ),
    "White Shapes": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "🄰Ⓑ🄲Ⓓ🄴Ⓕ🄶Ⓗ🄸Ⓙ🄺Ⓛ🄼Ⓝ🄾Ⓟ🅀Ⓡ🅂Ⓣ🅄Ⓥ🅆Ⓧ🅈Ⓩ🄰ⓑ🄲ⓓ🄴ⓕ🄶ⓗ🄸ⓙ🄺ⓛ🄼ⓝ🄾ⓟ🅀ⓡ🅂ⓣ🅄ⓥ🅆ⓧ🅈ⓩ1②3④5⑥7⑧9①0",
    ),
    "Big bubbles": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "A⃝B⃝C⃝D⃝E⃝F⃝G⃝H⃝I⃝J⃝K⃝L⃝M⃝N⃝O⃝P⃝Q⃝R⃝S⃝T⃝U⃝V⃝W⃝X⃝Y⃝Z⃝a⃝b⃝c⃝d⃝e⃝f⃝g⃝h⃝i⃝j⃝k⃝l⃝m⃝n⃝o⃝p⃝q⃝r⃝s⃝t⃝u⃝v⃝w⃝x⃝y⃝z⃝1⃝2⃝3⃝4⃝5⃝6⃝7⃝8⃝9⃝1⃝0⃝",
    ),
    "Keycap bubbles": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "A⃣B⃣C⃣D⃣E⃣F⃣G⃣H⃣I⃣J⃣K⃣L⃣M⃣N⃣O⃣P⃣Q⃣R⃣S⃣T⃣U⃣V⃣W⃣X⃣Y⃣Z⃣a⃣b⃣c⃣d⃣e⃣f⃣g⃣h⃣i⃣j⃣k⃣l⃣m⃣n⃣o⃣p⃣q⃣r⃣s⃣t⃣u⃣v⃣w⃣x⃣y⃣z⃣1⃣2⃣3⃣4⃣5⃣6⃣7⃣8⃣9⃣1⃣0⃣",
    ),
    "Ransom Bubble & Squares": (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz12345678910",  # pragma: allowlist secret
        "🅐Ⓑ🄲🅳🄴🅵ⒼⒽⒾⒿ🄺🅻Ⓜ🅝🅾🅿ⓆⓇ🅢Ⓣ🅤🆅Ⓦ🆇🅨🆉🄰🅱🅲🅳🄴🄵🄶🅗🅘ⓙ🅚🄻🅜🅝🅞🅟🆀🅁🆂🅣🆄🅥🆆🅇ⓨ🅉①➋345➏78➒10",
    ),
    "ukrainian": (
        "abvhgdezyijklmnoprstuf'ABVHGDEZYIJKLMNOPRSTUF'",  # pragma: allowlist secret
        "абвгґдезиійклмнопрстуфьАБВГҐДЕЗИІЙКЛМНОПРСТУФЬ",
    ),
    "serbian": (
        "abvgdđežzijklmnoprstćufhcčšABVGDĐEŽZIJKLMNOPRSTĆUFHCČŠ",  # pragma: allowlist secret
        "абвгдђежзијклмнопрстћуфхцчшАБВГДЂЕЖЗИЈКЛМНОПРСТЋУФХЦЧШ",
    ),
    "russian": (
        "abvgdezijklmnoprstufhcC'y'ABVGDEZIJKLMNOPRSTUFH'Y'",  # pragma: allowlist secret
        "абвгдезийклмнопрстуфхцЦъыьАБВГДЕЗИЙКЛМНОПРСТУФХЪЫЬ",
    ),
    "armenian": (
        "ABGDEVZTIKLMNOPJRSTUFQYCXHabgdevztiklmnoprsufqycxjhw",  # pragma: allowlist secret
        "აბგდევზთიკლმნოპჟრსტუფქყცხჰაბგდევზთიკლმნოპრსუფქყცხჯჰწ",
    ),
    "hindi": (
        "aeofbgdzhilmnxkprstywucjqAEOFBGDZHILMNXKPRSTYWUCJQ",  # pragma: allowlist secret
        "अइओफबीजीडीजड़एचआईअलऍमअनअक्सकेपीआरएसटीवायडब्लूयूसीजेक्यूअइओफबीजीडीजड़एचआईअलऍमअनअक्सकेपीआरएसटीवायडब्लूयूसीजेक्यू",
    ),
    "hebrew": (
        "abgdvzhilmnsfckrtABGDVZHILMNSFCKRT",  # pragma: allowlist secret
        "אבגדוזחילמנספצקרתאבגדוזחילמנספצקרת",
    ),
    "greek": (
        "avgdeziklmnxoprstyfAVGDEZIKLMNXOPRSTYF",  # pragma: allowlist secret
        "αβγδεζικλμνξοπρστυφΑΒΓΔΕΖΙΚΛΜΝΞΟΠΡΣΤΥΦ",
    ),
    "bulgarian": (
        "abvgdeziyklmnoprstufhABVGDEZIYKLMNOPRSTUFH",  # pragma: allowlist secret
        "абвгдезийклмнопрстуфхАБВГДЕЗИЙКЛМНОПРСТУФХ",
    ),
}


def _graphemes(text: str) -> list[str]:
    clusters: list[str] = []
    for char in text:
        if clusters and unicodedata.combining(char):
            clusters[-1] += char
        else:
            clusters.append(char)
    return clusters


def _table(name: str) -> dict[int, str]:
    source, target = TRANSLITERATORS_TABLES[name]
    clusters = _graphemes(target)
    if len(clusters) < len(source):
        raise ValueError(f"transliteration table {name!r} is shorter than its source")
    return str.maketrans({source[i]: clusters[i] for i in range(len(source))})


@InputTransform.register("transliterate")
class Transliterate(InputTransform[str, str]):
    """Replace letters with a randomly chosen look-alike table."""

    @override
    async def __call__(
        self, text: str, rng: np.random.Generator, trace: Trace[Any, Any]
    ) -> str:
        names = list(TRANSLITERATORS_TABLES)
        name = names[int(rng.integers(len(names)))]
        return text.translate(_table(name))
