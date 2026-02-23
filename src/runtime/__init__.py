__all__ = ["SFTTrainer"]


def __getattr__(name):
    if name == "SFTTrainer":
        from src.runtime.trainer import SFTTrainer

        return SFTTrainer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
