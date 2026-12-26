@echo off
setlocal
if not defined VS_BUILD_TOOLS set "VS_BUILD_TOOLS=%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools"
rem Builds the llama.cpp clone in refs\ with the CMake and Ninja that ship with the VS Build Tools. Output: third_party_build\llama-current
call "%VS_BUILD_TOOLS%\VC\Auxiliary\Build\vcvars64.bat" >nul
set P=%VS_BUILD_TOOLS%\Common7\IDE\CommonExtensions\Microsoft\CMake
set PATH=%P%\CMake\bin;%P%\Ninja;%PATH%
cmake -S "%~dp0..\refs\llama.cpp" -B "%~dp0..\third_party_build\llama-current" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DFETCHCONTENT_FULLY_DISCONNECTED=ON || exit /b 1
cmake --build "%~dp0..\third_party_build\llama-current" -j %1 --target llama-server llama-bench llama-perplexity llama-eval-callback
