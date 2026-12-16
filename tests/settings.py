SECRET_KEY = "test"
INSTALLED_APPS = ["hyperscale.ai"]
USE_TZ = True
DATABASES = {"default": {"ENGINE": "django.db.backends.sqlite3", "NAME": ":memory:"}}
