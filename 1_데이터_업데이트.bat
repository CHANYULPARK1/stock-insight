@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo [1/2] 최신 시세를 받는 중입니다 (3~5분)...
python pipeline\download.py || goto :err
echo 재무 데이터를 확인하는 중입니다 (일주일에 한 번만 새로 받습니다)...
python pipeline\fundamentals.py
echo [2/2] 신호를 계산하는 중입니다 (1분)...
set PYTHONPATH=pipeline
python pipeline\build.py || goto :err
python pipeline\logos.py
echo 완료되었습니다.
pause
exit /b
:err
echo 오류가 발생했습니다. 위 메시지를 확인해 주세요.
pause
