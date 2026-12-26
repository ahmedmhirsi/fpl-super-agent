@echo off
cd D:\fpl\fpl-super-agent
git status
echo.
echo ==== GIT LOG ====
git log --oneline -10
echo.
echo ==== GIT REMOTE ====
git remote -v
echo.
echo ==== GIT BRANCH ====
git branch -a
pause
