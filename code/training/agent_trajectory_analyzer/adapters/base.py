from abc import ABC, abstractmethod
from typing import Any, Dict, List


class TrajectoryAdapter(ABC):
    @abstractmethod
    def messages(self) -> List[Dict[str, Any]]:
        raise NotImplementedError

    @abstractmethod
    def task(self) -> str:
        raise NotImplementedError

