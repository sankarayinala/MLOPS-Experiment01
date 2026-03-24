from src.logger import get_logger
from src.custom_exception import CustomException
import sys

logger = get_logger(__name__)

def divide_numbers(a: float, b: float) -> float:
    try:
        if b == 0:
            raise CustomException("Division by zero is not allowed.")
        return a / b
    except CustomException as ce:
        logger.error(ce)
        raise
    except Exception as e:
        logger.error(f"An unexpected error occurred: {e}")
        return None
    
if __name__ == "__main__":
    try:
        logger.info("Starting division operation.")
        divide_numbers(10, 0)
    except CustomException as ce:
        logger.error(ce)
    