# Check sparse embedding restores by key and by request position

The [OneEmbedding readings](https://github.com/BBuf/how-to-learn-deep-learning-framework/blob/c6b23da263099b5fe8cfbb63695678c9d75a5b62/README.md#L110-L114) cover the persistent table and its full and LRU caches. In the persistent-table interface, key size and value size describe fixed-width records. A lookup returns `n_missing` plus `missing_indices`. The implementation records the **position within the request** for every miss. A row whose bytes are zero can still be a hit. Callers must check the reported positions before interpreting values. [Interface](https://github.com/Oneflow-Inc/oneflow/blob/25c8978c1c8b1371ef6aa4187dae4495bd233c35/oneflow/core/embedding/persistent_table.h) · [Lookup](https://github.com/Oneflow-Inc/oneflow/blob/25c8978c1c8b1371ef6aa4187dae4495bd233c35/oneflow/core/embedding/persistent_table.cpp#L446-L474)

Choose a small lookup batch whose IDs are not the same as their request positions. Save a snapshot, overwrite a known row, and insert one of the missing keys. After restore, verify the old value and the old absence. This CPU exercise uses SQLite's backup API as an independent reference for the expected observations.

```python
from contextlib import closing
import sqlite3
import struct

def lookup(conn, keys):
    values, missing = [], []
    for index, key in enumerate(keys):
        row = conn.execute("SELECT v FROM embedding WHERE k = ?", (key,)).fetchone()
        if row is None:
            missing.append(index)
        values.append(None if row is None else struct.unpack("<ff", row[0]))
    return values, missing

with closing(sqlite3.connect(":memory:")) as live, closing(sqlite3.connect(":memory:")) as snap:
    live.execute("CREATE TABLE embedding(k INTEGER PRIMARY KEY, v BLOB NOT NULL)")
    def put(key, x, y):
        live.execute("INSERT OR REPLACE INTO embedding VALUES (?, ?)",
                     (key, struct.pack("<ff", x, y)))
        live.commit()
    put(80, 0, 0)
    keys = [13, 80, 13, 91]
    before = lookup(live, keys)
    assert before == ([None, (0, 0), None, None], [0, 2, 3])
    live.backup(snap)
    put(80, 8, 9)
    put(13, 1, 2)
    assert lookup(live, keys) == ([(1, 2), (8, 9), (1, 2), None], [3])
    snap.backup(live)
    assert lookup(live, keys) == before
```

When running this check against a OneFlow build, use an isolated table directory and a fresh snapshot name. Compare visible lookup results before studying physical I/O. A hit at a cache layer or different chunk offsets can implement the same logical mapping. OneFlow's store test also switches between an initially empty snapshot and a populated one. [Snapshot and lookup test](https://github.com/Oneflow-Inc/oneflow/blob/25c8978c1c8b1371ef6aa4187dae4495bd233c35/oneflow/core/embedding/key_value_store_test.cpp#L95-L147)
