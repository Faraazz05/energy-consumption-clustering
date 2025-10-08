"""
Main Flask Application Module
Contains the core Flask app setup and configuration
"""

from flask import Flask
from app.app import create_app
import os

# Create Flask application
app = create_app()

if __name__ == '__main__':
    # Get configuration from environment
    debug_mode = os.environ.get('FLASK_DEBUG', 'False').lower() == 'true'
    host = os.environ.get('FLASK_HOST', '0.0.0.0')
    port = int(os.environ.get('FLASK_PORT', 5000))

    app.run(
        host=host,
        port=port,
        debug=debug_mode,
        threaded=True
    )
