# Efficient NN: квантизация Qwen2.5-1.5B

Сравнение FP16, bitsandbytes INT8, NF4 и GPTQ 4-bit (group size 128 и 32).
Метрики: perplexity на WikiText-2, токенов/с, пиковая память, размер модели.

Запуск: открыть `quantization_benchmark.ipynb` в Google Colab, включить GPU T4, Run all.
Результаты: `results.json`, `results.csv`, `results.png`.
