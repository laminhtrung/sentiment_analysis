cd /root/trunglm8/sentiment_analysis
export PYTHONPATH=$(pwd)
python scripts/train.py --config configs/model_text_only.yaml --device cuda:1\
  
