"""
Helper utility functions
"""
import pandas as pd
import numpy as np
import yaml
import os
from typing import Dict, Any, Optional
from datetime import datetime


def load_config(config_path: str = "config/config.yaml") -> Dict[str, Any]:
    """
    Load configuration from YAML file
    
    Args:
        config_path: Path to config file
    
    Returns:
        Dictionary of configuration values
    """
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config
    except FileNotFoundError:
        print(f"Config file not found: {config_path}")
        return {}
    except Exception as e:
        print(f"Error loading config: {str(e)}")
        return {}


def save_config(config: Dict[str, Any], config_path: str = "config/config.yaml"):
    """
    Save configuration to YAML file
    
    Args:
        config: Dictionary of configuration values
        config_path: Path to save config file
    """
    os.makedirs(os.path.dirname(config_path), exist_ok=True)
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    print(f"Config saved to {config_path}")


def ensure_directories(*dirs):
    """
    Ensure directories exist, create if they don't
    
    Args:
        *dirs: Variable number of directory paths
    """
    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)


def format_number(num: float, decimals: int = 2) -> str:
    """
    Format number with specified decimal places
    
    Args:
        num: Number to format
        decimals: Number of decimal places
    
    Returns:
        Formatted string
    """
    return f"{num:.{decimals}f}"


def get_latest_file(directory: str, pattern: str = "*") -> Optional[str]:
    """
    Get the latest file in a directory matching a pattern
    
    Args:
        directory: Directory to search
        pattern: File pattern to match
    
    Returns:
        Path to latest file or None
    """
    import glob
    
    files = glob.glob(os.path.join(directory, pattern))
    if not files:
        return None
    
    return max(files, key=os.path.getctime)


def log_message(message: str, log_file: str = "logs/app.log"):
    """
    Log a message to file
    
    Args:
        message: Message to log
        log_file: Path to log file
    """
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(log_file, 'a') as f:
        f.write(f"[{timestamp}] {message}\n")


def print_separator(char: str = "=", length: int = 50):
    """
    Print a separator line
    
    Args:
        char: Character to use for separator
        length: Length of separator
    """
    print(char * length)


def validate_dataframe(df: pd.DataFrame, required_columns: list) -> bool:
    """
    Validate that DataFrame has required columns
    
    Args:
        df: DataFrame to validate
        required_columns: List of required column names
    
    Returns:
        True if all columns present, False otherwise
    """
    missing = set(required_columns) - set(df.columns)
    if missing:
        print(f"Missing required columns: {missing}")
        return False
    return True
