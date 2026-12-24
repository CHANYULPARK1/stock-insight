@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo 과거 성적표와 AI 모델을 다시 만듭니다 (20~30분). 한 달에 한 번 정도면 충분합니다.
set PYTHONPATH=pipeline
python pipeline\pit.py --refresh || goto :err
python pipeline\train.py || goto :err
python pipeline\trust.py || goto :err
python pipeline\build.py || goto :err
echo 완료되었습니다.
pause
exit /b
:err
echo 오류가 발생했습니다. 위 메시지를 확인해 주세요.
pause
