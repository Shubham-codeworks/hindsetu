import sys
from types import ModuleType
from src.logger import get_logger

logger = get_logger(__name__)


def error_message_detail(error: Exception, error_detail: ModuleType = sys) -> str:
    """
    Extracts file name, line number, and error message from the active traceback.
    """
    _, _, exc_tb = error_detail.exc_info()

    file_name = exc_tb.tb_frame.f_code.co_filename if exc_tb else "Unknown"
    line_number = exc_tb.tb_lineno if exc_tb else "Unknown"

    return (
        f"Error occurred in python script [{file_name}] "
        f"at line [{line_number}] | Error: [{str(error)}]"
    )

class CustomException(Exception):
    def __init__(self, error: Exception, error_detail: ModuleType = sys):
        super().__init__(str(error))
        self.error_message = error_message_detail(error, error_detail=error_detail)
        logger.error(self.error_message)

    def __str__(self) -> str:
        return self.error_message