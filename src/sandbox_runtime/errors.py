"""Dependency-free errors shared by host drivers and guest file helpers."""


class SandboxError(RuntimeError):
    pass


class ExportRefused(SandboxError):
    """The guest file can't be taken out as it is; asking again without changing it gives the same answer."""

    def __init__(self, reason: str, size: int, limit: int):
        super().__init__(reason)
        self.reason, self.size, self.limit = reason, size, limit
