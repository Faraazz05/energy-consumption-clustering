"""
Flask Application Factory for Energy Consumption Clustering
Creates and configures Flask application with all components
"""

from flask import Flask, render_template
from flask_cors import CORS
import logging
import os
from src.config import config_by_name
from src.utils import Logger

def create_app(config_name=None):
    """
    Application factory pattern for Flask app creation

    Args:
        config_name: Configuration name ('development', 'production', 'testing')

    Returns:
        Configured Flask application
    """
    # Create Flask instance
    app = Flask(__name__)

    # Load configuration
    if config_name is None:
        config_name = os.environ.get('FLASK_ENV', 'development')

    config_class = config_by_name.get(config_name, config_by_name['default'])
    app.config.from_object(config_class)

    # Initialize extensions
    CORS(app)  # Enable CORS for all routes

    # Setup logging
    setup_logging(app)

    # Register blueprints/routes
    register_routes(app)

    # Error handlers
    register_error_handlers(app)

    # Context processors
    register_context_processors(app)

    app.logger.info(f"Flask app created with {config_name} configuration")
    return app

def setup_logging(app):
    """Setup application logging"""
    if not app.debug and not app.testing:
        # Production logging
        if not os.path.exists('logs'):
            os.mkdir('logs')

        file_handler = logging.FileHandler('logs/app.log')
        file_handler.setFormatter(logging.Formatter(
            '%(asctime)s %(levelname)s: %(message)s [in %(pathname)s:%(lineno)d]'
        ))
        file_handler.setLevel(logging.INFO)
        app.logger.addHandler(file_handler)
        app.logger.setLevel(logging.INFO)
        app.logger.info('Energy Clustering Application startup')

def register_routes(app):
    """Register application routes"""
    from app.routes import main_bp
    app.register_blueprint(main_bp)

def register_error_handlers(app):
    """Register error handlers"""

    @app.errorhandler(404)
    def not_found_error(error):
        return render_template('errors/404.html'), 404

    @app.errorhandler(500)
    def internal_error(error):
        app.logger.error(f'Server Error: {error}')
        return render_template('errors/500.html'), 500

    @app.errorhandler(Exception)
    def handle_exception(error):
        app.logger.error(f'Unhandled exception: {error}')
        return {'error': 'Internal server error'}, 500

def register_context_processors(app):
    """Register template context processors"""

    @app.context_processor
    def inject_config():
        return {
            'app_name': 'Energy Clustering Dashboard',
            'version': '1.0.0'
        }
