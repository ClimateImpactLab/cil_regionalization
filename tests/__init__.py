# Every test config reads under the test's own temporary folder, wherever
# pytest puts it, so the tests declare the disk itself as their one root.
# The tests of roots declare their own.
ROOTS = {"disk": "/"}
