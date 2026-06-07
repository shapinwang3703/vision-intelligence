"""
Shared utilities for all extractors.
"""

import subprocess
from typing import Optional


def run_pdftotext(pdf_path: str, first_page: int = 1, last_page: Optional[int] = None, timeout: int = 30) -> list[str]:
    """Run pdftotext -layout and return list of page texts.
    
    Args:
        pdf_path: Path to PDF file.
        first_page: First page to extract (1-indexed).
        last_page: Last page to extract (None = all pages).
        timeout: Timeout in seconds.
    
    Returns:
        List of strings, one per page.
    """
    cmd = ['pdftotext', '-layout']
    if first_page:
        cmd += ['-f', str(first_page)]
    if last_page:
        cmd += ['-l', str(last_page)]
    cmd += [pdf_path, '-']
    
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    pages = result.stdout.split("\f")
    return [p.strip() for p in pages if p.strip()]