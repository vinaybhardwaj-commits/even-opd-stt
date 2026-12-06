import sentencepiece as spm,os
D=os.path.expanduser('~/oc/fable/unified-v04-20261206')
spm.SentencePieceTrainer.train(input=D+'/data/latin_text.txt',model_prefix=D+'/data/latin_spm',vocab_size=768,model_type='bpe',character_coverage=1.0,input_sentence_size=2000000,shuffle_input_sentence=True,hard_vocab_limit=False)
print('SPM_DONE')
