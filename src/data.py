import json, zipfile
import pandas as pd

def load_zip(path):
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.endswith(".json")]
        if len(names) != 1:
            raise ValueError(f"Expected one JSON in {path}, found {names}")
        payload = json.load(z.open(names[0]))
    return pd.json_normalize(payload["Records"])
