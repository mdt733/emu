"""Small default upload: keep numerical evidence; binary replay and memory stay local."""
import hashlib,json
from pathlib import Path

class AnalysisArchive:
    def __init__(self,root,zip_file):
        self.root=Path(root).resolve()
        self.zip=zip_file
        self.omitted=[]
        self.included=set()

    def add(self,path):
        path=Path(path)
        rel=path.relative_to(self.root).as_posix()
        if not path.resolve().is_relative_to(self.root) or rel in self.included:
            return
        self.included.add(rel)
        if path.suffix.lower()==".npz":
            h=hashlib.sha256()
            with path.open("rb") as f:
                for block in iter(lambda:f.read(1048576),b""):h.update(block)
            self.omitted.append(dict(path=rel,bytes=path.stat().st_size,sha256=h.hexdigest(),
                reason="Local replay/teaching arrays retained; not needed for numerical analysis"))
        else:
            self.zip.write(path,rel)

    def finish(self):
        self.zip.writestr("archive-scope.json",json.dumps(dict(schema="emu-analysis-archive-v1",
            note="Numerical evidence and original provenance receipts retained. Binary members listed below remain in the original local study; this ZIP is intentionally not a complete restorable teaching or replay archive.",
            omitted=self.omitted,omitted_bytes=sum(x["bytes"] for x in self.omitted)),indent=2)+"\n")
