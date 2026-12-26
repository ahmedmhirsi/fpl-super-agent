@echo off
setlocal
cd D:\fpl\fpl-super-agent
echo.
echo ==== GIT STATUS ====
git status
echo.
echo ==== GIT LOG (last 10) ====
git log --oneline -10
echo.
echo ==== GIT BRANCH ====
git branch -a
echo.
echo ==== GIT REMOTE ====
git remote -v
echo.
echo ==== TRY PUSH ====
git push origin main 2>&1
echo.
pause
