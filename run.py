"""
Energy Consumption Clustering Application
Main entry point for the Flask application
"""

import os
from app.app import create_app
from src.config import DevelopmentConfig, ProductionConfig, TestingConfig

def main():
    """Main application entry point"""
    # Get environment
    env = os.environ.get('FLASK_ENV', 'development').lower()

    # Select configuration
    if env == 'production':
        config = ProductionConfig
    elif env == 'testing':
        config = TestingConfig
    else:
        config = DevelopmentConfig

    # Create Flask app
    app = create_app(config)

    # Run application
    if __name__ == '__main__':
        app.run(
            host=config.HOST,
            port=config.PORT,
            debug=config.DEBUG
        )

if __name__ == '__main__':
    main()
