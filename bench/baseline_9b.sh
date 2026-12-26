O="${USERPROFILE//\\//}/AppData/Local/Programs/Ollama/lib/ollama"; B="${USERPROFILE//\\//}/.ollama/models/blobs"
L="${USERPROFILE//\\//}/.lmstudio/extensions/backends/llama.cpp-win-x86_64-vulkan-avx2-2.86.0"
M=$B/sha256-df13d66021cef676f82be74053220fd75af6bf2a6a7fb77f5222ab9e50744a7a
N="${NOTE:-saccade CPU training 5 threads}"
run(){ n=$1; shift; python coord/pc.py run --who engine --what "baseline $n" --cpu 3 --ram 5 --gpu --vram 8 --minutes 5 --wait 10 -- python -u bench/server_bench.py --name $n --out results/baseline/$n.json --load-note "$N" "$@"; echo "exit $?"; sleep 8; }
case $1 in
vk) run qwen38-9b-q4km-vk-ollama --server $O/llama-server.exe --backend-dll $O/vulkan/ggml-vulkan.dll --model "$M" --prompts 128,512,2048,7000 --gen 128;;
hip) run qwen38-9b-q4km-hip-ollama --server $O/llama-server.exe --backend-dll $O/rocm_v7_1/ggml-hip.dll --model "$M" --prompts 128,512,2048,7000 --gen 128;;
lm) run qwen38-9b-q4km-vk-lmstudio286 --server $L/llama-server.exe --model "$M" --prompts 128,512,2048,7000 --gen 128;;
mtp) run qwen38-9b-q4km-vk-lmstudio286-mtp$2 --server $L/llama-server.exe --model "$M" --prompts 512,2048 --gen 256 --extra="--spec-type draft-mtp --spec-draft-n-max $2";;
esac
