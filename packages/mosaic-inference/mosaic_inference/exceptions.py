class BundleError(ValueError):
    """Bundle assets or their scientific contract are incompatible."""


class RequestError(ValueError):
    """A request cannot be interpreted within the native scientific contract."""
