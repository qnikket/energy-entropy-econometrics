def pytest_configure(config):
    config.addinivalue_line("markers", "slow: takes minutes; leave it out with -m 'not slow'")
