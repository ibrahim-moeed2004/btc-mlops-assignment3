
import os

bind = "0.0.0.0:5000"

# One worker initially, because model reload is process-local.
workers = 1
threads = 2

worker_class = "gthread"
timeout = 120
graceful_timeout = 30

accesslog = "-"
errorlog = "-"
loglevel = os.getenv("LOG_LEVEL", "info")
