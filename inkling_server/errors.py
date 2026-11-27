def error_message(error):
    """Give clients an actionable message even for exceptions without text."""
    if message := str(error).strip():
        return message
    if isinstance(error, TimeoutError):
        return "The operation timed out. Check whether the worker is ready and try again."
    if isinstance(error, MemoryError) or type(error).__name__ == "OutOfMemoryError":
        return "The worker ran out of memory. Check available memory before retrying."
    if isinstance(error, ConnectionError):
        return "The worker connection closed. Check service status before retrying."
    return f"The operation failed ({type(error).__name__}). Use the request ID to inspect diagnostics."


class ModelLoadCancelled(Exception):
    """The current model load was cancelled by the caller."""
