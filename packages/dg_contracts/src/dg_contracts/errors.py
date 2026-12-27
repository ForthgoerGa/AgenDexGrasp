class BoundaryViolationError(Exception):
    pass


class BudgetExceededError(BoundaryViolationError):
    pass


class StaleObservationError(BoundaryViolationError):
    pass


class ReplayTokenError(BoundaryViolationError):
    pass


class UnauthorizedToolError(BoundaryViolationError):
    pass


class InvalidContractError(ValueError):
    pass
