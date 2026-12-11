import importlib
from typing import Any, Dict, Type, TypeVar


T = TypeVar("T")


def load_class(path: str, expected_base: Type[T]) -> Type[T]:
    """Load `package.module:ClassName` and enforce its framework interface."""
    if ":" not in path:
        raise ValueError("class path must use package.module:ClassName")
    module_name, class_name = path.rsplit(":", 1)
    module = importlib.import_module(module_name)
    value = getattr(module, class_name)
    if not isinstance(value, type) or not issubclass(value, expected_base):
        raise TypeError(f"{path} must inherit {expected_base.__module__}.{expected_base.__name__}")
    return value


def create(path: str, expected_base: Type[T], kwargs: Dict[str, Any]) -> T:
    return load_class(path, expected_base)(**kwargs)
