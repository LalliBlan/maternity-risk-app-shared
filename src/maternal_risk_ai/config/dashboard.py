"""Fail explicitly when an old Streamlit process retains incompatible settings."""


class DashboardConfigurationError(RuntimeError):
    """A process restart is required; missing settings must never get defaults."""


def validate_dashboard_settings(settings):
    required = ('presentation_mode_enabled', 'presentation_max_cost_usd',
        'clinical_review_compact_evidence', 'nutrition_review_policy')
    missing = [name for name in required if not hasattr(settings, name)]
    if missing:
        raise DashboardConfigurationError(
            'The running Settings object is incompatible with this dashboard: missing '
            + ', '.join(missing) + '. Stop the existing project Streamlit process on '
            'port 8501 completely, then restart Maternity: Provider Dashboard '
            '(Presentation) with the project .venv. A browser refresh does not '
            'replace cached Python imports. Do not start a second server on the same port.')
