from pathlib import Path
import shutil
from setuptools import setup
from setuptools.command.build_py import build_py as _build_py


class build_py(_build_py):
    def run(self) -> None:
        super().run()
        sdk_root = Path(__file__).resolve().parent
        src_lib = sdk_root / "lib"
        if not src_lib.is_dir():
            return
        dst_lib = Path(self.build_lib) / "pandora_qwen3_1_7b" / "_lib"
        if dst_lib.exists():
            shutil.rmtree(dst_lib)
        dst_lib.mkdir(parents=True, exist_ok=True)
        for entry in src_lib.iterdir():
            if entry.is_symlink():
                (dst_lib / entry.name).symlink_to(entry.readlink())
            elif entry.is_file():
                shutil.copy2(entry, dst_lib / entry.name)
        pnpu_dir = sdk_root / "lib/pnpu"
        if pnpu_dir.is_dir():
            shutil.copytree(pnpu_dir, dst_lib / "pnpu", symlinks=True)


setup(cmdclass={"build_py": build_py})
