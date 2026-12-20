"""Load a project-local fix for an uninitialized variable in MJX 3.5.0."""
from importlib.metadata import distribution
from importlib.util import spec_from_file_location
from hashlib import sha256
from pathlib import Path
import sys


def prepare():
    name = "mujoco.mjx.third_party.mujoco_warp._src.sensor"
    source = distribution("mujoco-mjx").locate_file(name.replace(".", "/") + ".py")
    code = source.read_bytes().replace(b"\r\n", b"\n")
    bad = b"  else:  # UNKNOWN\n    axis = wp.vec3(xmat[0, frame_axis], xmat[1, frame_axis], xmat[2, frame_axis])"
    if bad not in code:
        return
    if sha256(code).hexdigest() != "296b4ab33c01c0f5fd541dd013d7f09fa3b941f2cf69db9fb36ea6b7dfde67c7":
        raise RuntimeError("Unexpected MJX sensor.py version")
    # Only the unreachable UNKNOWN frame type changes. Panda uses contact sensors.
    fixed = code.replace(bad, b"  else:  # UNKNOWN\n    axis = wp.vec3(0.0)")
    target = Path(__file__).resolve().parents[1] / ".cache" / "mjx" / "sensor.py"
    target.parent.mkdir(exist_ok=True, parents=True)
    if not target.exists() or target.read_bytes() != fixed:
        target.write_bytes(fixed)

    class SensorLoader:
        @staticmethod
        def find_spec(fullname, path=None, target_module=None):
            if fullname == name:
                return spec_from_file_location(name, target)
            return None

    if name in sys.modules:
        raise RuntimeError("Load compatibility fix before MJX")
    sys.meta_path.insert(0, SensorLoader())
