"""Historical M6.5 DEV manifest relocation is allowed only with identical JSON."""
import json
import tempfile
import unittest
from pathlib import Path

from scripts.run_k7_m65_protocol_audit import historical_manifest_equivalent


class ManifestRelocationTests(unittest.TestCase):
    def test_equal_historical_and_new_manifests(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            old=root/"historical"
            new=root/"new"
            old.mkdir()
            new.mkdir()
            first=old/"full_manifest.json"
            second=new/"full_manifest.json"
            content={"seed":42,"held_cities":["A"],
                     "train":[0,1],"source_val":[2]}
            first.write_text(json.dumps(content))
            second.write_text(json.dumps(content,indent=2))
            ok,detail=historical_manifest_equivalent(first,second,old)
            self.assertTrue(ok,detail)

    def test_differing_data_or_missing_old_manifest_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            old=root/"historical"
            new=root/"new"
            old.mkdir()
            new.mkdir()
            first=old/"full_manifest.json"
            second=new/"full_manifest.json"
            first.write_text(json.dumps({"train":[1,2],"seed":42}))
            second.write_text(json.dumps({"train":[1,3],"seed":42}))
            ok,_=historical_manifest_equivalent(first,second,old)
            self.assertFalse(ok)
            first.unlink()
            ok,_=historical_manifest_equivalent(first,second,old)
            self.assertFalse(ok)

    def test_recorded_path_outside_old_root_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            old=root/"historical"
            new=root/"new"
            old.mkdir()
            new.mkdir()
            first=root/"untrusted.json"
            second=new/"full_manifest.json"
            first.write_text('{"seed":42}')
            second.write_text('{"seed":42}')
            ok,_=historical_manifest_equivalent(first,second,old)
            self.assertFalse(ok)


if __name__=="__main__":
    unittest.main()
