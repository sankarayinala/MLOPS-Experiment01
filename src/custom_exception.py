import traceback
import sys

class CustomException(Exception):
    def __init__(self, message, original_exception=None):
        self.message = message
        self.original_exception = original_exception
        super().__init__(message)




    @staticmethod
    def get_detailed_error_message(error_message: str):
        exc_type, exc_value, exc_tb = sys.exc_info()
        if exc_tb is None:
            return f"Error Message: {error_message}"
        file_name = exc_tb.tb_frame.f_code.co_filename
        line_number = exc_tb.tb_lineno
        error_type_name = exc_type.__name__ if exc_type else "Unknown"
        return f"Error Type: {error_type_name}\nError Message: {error_message}\nFile: {file_name}\nLine: {line_number}"
    
    def __str__(self):
        return self.get_detailed_error_message(self.message)
    
