# logging_util.py
import os
import sys
from contextvars import ContextVar, copy_context
from typing import Dict, Any, Optional

from loguru import logger
from utils.logger_init import logger  # Import pre-configured logger

# Context management
_request_context: ContextVar[Dict[str, Any]] = ContextVar('fastapi_request_context', default={})
# Get the absolute path of the current file
CURRENT_FILE_PATH = os.path.abspath(__file__)
# Get the directory containing the current file
BASE_DIR = os.path.dirname(CURRENT_FILE_PATH)

def set_context(**kwargs):
    """Set/merge context values in a new dict (safe with ContextVar copy-on-write)."""
    try:
        # Merge with existing context so incremental updates (e.g. request_time_ms)
        # do not wipe user_id / session_id / request_id mid-request.
        # Middleware calls clear_context() in finally to prevent cross-request leaks.
        new_context = get_context()
        new_context.update(kwargs)
        _request_context.set(new_context)
        logger.debug(f"Context set: {new_context}")
    except Exception as e:
        logger.error(f"Error setting context: {str(e)}")

def get_context() -> Dict[str, Any]:
    """
    Get the current context dictionary
    Returns a copy to prevent modification of the context
    """
    try:
        return dict(_request_context.get())  # Return a copy
    except Exception as e:
        logger.error(f"Error getting context: {str(e)}")
        return {}

def clear_context():
    """lear all context values"""
    try:
       _request_context.set({})
       logger.debug("Context cleared")  # Debug log
    except Exception as e:
       logger.error(f"Error clearing context: {str(e)}")

def truncate_id(id_str: str, length: int = 32) -> str:
    """Truncate ID strings to a specified length while keeping the prefix"""
    if not id_str or len(id_str) <= length:
        return id_str
    
    # Keep the prefix (e.g., 'sess_' or 'req_') and truncate the rest
    parts = id_str.split('_', 1)
    if len(parts) > 1:
        return f"{parts[0]}_{parts[1][:length]}"
    return id_str[:length]

class SimplifiedContextFilter:
    def __call__(self, record):
        try:
            context = get_context()
            filtered_context = {
                'user_id': context.get('user_id', 'unknown'),
                'session_id': truncate_id(context.get('session_id', 'unknown')),
                'request_id': truncate_id(context.get('request_id', 'unknown'))
            }
            record["extra"].update(filtered_context)
            return True
        except Exception as e:
            logger.error(f"Error in context filter: {str(e)}")
            return True

def configure_logger(log_file="app.log", max_bytes=10 * 1024 * 1024, backup_count=5):
    """Configure logger with context support"""
    # Lazy import to avoid circular dependency
    from config.common_settings import CommonConfig
    config = CommonConfig()
    
    logger.remove()

    # Format string with extra context
    log_format = (
        "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
        "{level.icon} {level.name:<8} | "
        "<blue>{thread.name}</blue> | "
        # "<blue>{process.id}</blue> | "
        "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
        "{extra} | "
        "{message}"
    )

    # Get logging configuration
    logging_levels = config.config.get("app", {}).get("logging.level", {})
    root_level = logging_levels.get("root", "INFO")

    def log_filter(record):
        """Filter log records based on module name with hierarchical path support"""
        module_name = record["name"]
        
        # Find the most specific matching package path
        matching_level = root_level
        matching_length = 0
        
        for pkg_path, level in logging_levels.items():
            if pkg_path != "root" and module_name.startswith(pkg_path):
                path_length = len(pkg_path.split('.'))
                if path_length > matching_length:
                    matching_level = level
                    matching_length = path_length
        
        return record["level"].name >= matching_level

    # Add file handler
    logger.add(
        sink=log_file,
        format=log_format,
        filter=lambda record: SimplifiedContextFilter()(record) and log_filter(record),
        colorize=False,
        enqueue=True,
        rotation=max_bytes,
        retention=backup_count,
        catch=True,
        level="DEBUG"  # Base level - actual filtering done by log_filter
    )

    # Console handler
    logger.add(
        sink=sys.stdout,
        format=log_format,
        filter=lambda record: SimplifiedContextFilter()(record) and log_filter(record),
        colorize=True,
        enqueue=True,
        catch=True,
        level="DEBUG"  # Base level - actual filtering done by log_filter
    )

    return logger


# Initialize the logger
logger = configure_logger(os.path.join(BASE_DIR, "../app.log"))
logger.level("INFO")

if __name__ == "__main__":
    logger.info("This is an info message.")
