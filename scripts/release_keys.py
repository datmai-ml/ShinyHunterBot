"""Release every key the bot uses. Run this if a key is ever left stuck down:

    python scripts/release_keys.py
"""
import common

if __name__ == '__main__':
    common.release_all_keys()
