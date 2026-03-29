from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

SECRET_KEY = 'dev-key-for-study-only'
DEBUG = True
ALLOWED_HOSTS = [
    "localhost", "127.0.0.1", "[::1]",
    ".ngrok-free.app",   # cho phép mọi subdomain của ngrok-free.app
]

# để tránh lỗi CSRF khi submit form qua HTTPS của ngrok
CSRF_TRUSTED_ORIGINS = [
    "https://*.ngrok-free.app",
]

INSTALLED_APPS = [
    'django.contrib.admin',
    'django.contrib.auth',
    'django.contrib.contenttypes',
    'django.contrib.sessions',
    'django.contrib.messages',
    'django.contrib.staticfiles',
    'search',
]

MIDDLEWARE = [
    'django.middleware.security.SecurityMiddleware',
    'django.contrib.sessions.middleware.SessionMiddleware',
    'django.middleware.common.CommonMiddleware',
    'django.middleware.csrf.CsrfViewMiddleware',
    'django.contrib.auth.middleware.AuthenticationMiddleware',
    'django.contrib.messages.middleware.MessageMiddleware',
    'django.middleware.clickjacking.XFrameOptionsMiddleware',
]

ROOT_URLCONF = 'medsearch.urls'

TEMPLATES = [
    {
        'BACKEND': 'django.template.backends.django.DjangoTemplates',
        'DIRS': [],
        'APP_DIRS': True,
        'OPTIONS': {
            'context_processors': [
                'django.template.context_processors.debug',
                'django.template.context_processors.request',
                'django.contrib.auth.context_processors.auth',
                'django.contrib.messages.context_processors.messages',
            ],
        },
    },
]

WSGI_APPLICATION = 'medsearch.wsgi.application'

DATABASES = {
    'default': {
        'ENGINE': 'django.db.backends.sqlite3',
        'NAME': BASE_DIR / 'db.sqlite3',
    }
}

LANGUAGE_CODE = 'vi'
TIME_ZONE = 'Asia/Ho_Chi_Minh'
USE_I18N = True
USE_TZ = True

STATIC_URL = 'static/'
STATICFILES_DIRS = [ BASE_DIR / 'static' ]

DEFAULT_AUTO_FIELD = 'django.db.models.BigAutoField'

# Path to data directory
DATA_DIR = BASE_DIR / 'data'

# Đường dẫn mặc định tới script evaluate/eval_report.py
EVAL_PY_PATH = BASE_DIR / "evaluate" / "eval_report.py"

# Ground-truth mặc định
EVAL_GT_PATH = BASE_DIR / "evaluate" / "ground_truth.json"

MEDSEARCH_CORPUS_PATH = str(DATA_DIR / "medicines.json")
MEDSEARCH_INDEX_PATH = str(DATA_DIR / "inverted_index.json")
