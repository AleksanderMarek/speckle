from .SpeckleImage import SpeckleImage

try:
    from .VirtExp import VirtExp
except ModuleNotFoundError as error:
    # Patterns do not need Blender, so its absence matters only to VirtExp
    if error.name not in ("bpy", "mathutils"):
        raise

    def __getattr__(name):
        if name == "VirtExp":
            raise ImportError(
                "VirtExp needs Blender's Python module bpy 3.4.0: "
                "see Installation in README.md")
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
