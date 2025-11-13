# zipa
refactor the [zipa](https://github.com/lingjzhu/zipa.git) 
- eliminate all k2 dependency
- eliminate other dependencies
- eliminate and remain only for CRCTC Model [anyspeech/zipa-large-crctc-500k](https://huggingface.co/anyspeech/zipa-large-crctc-500k/resolve/main/zipa_large_crctc_500000_avg10.pth?download=true)

### setup 
git clone zipa repository. need ipa tokenizer `ipa_simplified/unigram_127.model` from author's repository 
```
git clone https://github.com/lingjzhu/zipa.git
```

### run script 

```
! python zipa_inference.py --model-name anyspeech/zipa-large-crctc-500k --zipa-repo-dir /content/zipa  --audio-file /content/wavs
```


### result 
```
zipa model load success
zipa files load success 2 files

No | filename                 |   sec |   tic | tokens | ipa output
 1 | v1.wav                   |  2.0s | 395ms |     20 | ðəɹoʊmæntsʌvpaɪɹəsi
 2 | v2.wav                   | 10.8s | 120ms |     55 | ɔpirwlmɛbɛkɔsɛswaanpypɛrtalɛgdɨpʂɛbrnɛliʃmɨpʂɛstibɔkɔ̃
```
