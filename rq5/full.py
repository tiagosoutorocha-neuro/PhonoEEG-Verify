"""Stream selected members without extracting archive paths or overwriting duplicate names."""

import shutil
import tarfile


def unpack(stream, folder):
    folder.mkdir(parents=True, exist_ok=True)
    names = set()
    with tarfile.open(fileobj=stream, mode="r|bz2", bufsize=1024 * 1024) as tar:
        for x in tar:
            if not x.isfile():
                continue
            name = x.name.split("/")[-1]
            if name in ("epoch_data.mat", "epoch_inds.mat") or name.endswith(
                (".set", ".fdt")
            ):
                if name in names:
                    continue
                if x.size > 1024**3 or "\\" in name or ":" in name:
                    raise ValueError(name)
                names.add(name)
                print(name, x.size, flush=True)
                with (folder / name).open("xb") as f:
                    shutil.copyfileobj(tar.extractfile(x), f)
