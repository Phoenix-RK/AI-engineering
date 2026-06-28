Build GPT

Focus is on Transformer based language model
and we would build character based language model

**Steps:**
- Dataset
- Tokenization - encoding, decoding
- Training, testing dataset
- Batching - batch_size, block_size
- Bigram module

------



**Tokenization:**

Qns:
- why do we need to tokenize?
- what does tokenize mean?
- is encoding and decoding called tokenizer? 

Read:
- Google - SentencePiece
- OpenAI - tiktoken - - BytePairEncoding tokenizer (BPE)

The kind of encodings vary with tradeoff of code book size and sequence lenghts

we can have long sequence of integeres and less vocabularies 
(hii there - 46, 47,47,1,58,46,43,56,43). vocab size 65

very small sequence of integers and long vocabularies (hii there - 71, 4178, 612 ). vocab size 50257

**Batching**
- batch_size -> how many independent sequences we will process in parallel
- block_size -> maximum context length for predictions
- torch.randint(low =0, high, (batch_size,))
	- here randint expects batch_size to be tuple. thats why we need cover it with paranthesis and a comma.
	- print(type((4))) -> int
	- print(type( (4,0) )) -> tuple
	- why pytorch requires tuples for shapes?
		- The `size` parameter in PyTorch dictates the **number of dimensions (axes)** your final tensor will have.
		- **1D Vector**: If you only want a flat line of numbers, you must still provide a tuple architecture. Passing `(batch_size,)` tells PyTorch: _"Create a tensor with exactly **one dimension**, and make its length equal to `batch_size`."_
**Bigram model**
- Bigram model predicts - given a character what is the next character and to do that we need a score for every possible next character. 
- nn.Embedding(vocab_size,vocab_size ) -> creates a table of this scores(logits) for every character to possible next character
- From the token_embedding_table, we can get the scores of all the next possible character of a token
  **What is** **B, T, C****?**
  - **B** = Batch size (how many sequences we process in parallel, e.g., 32)
  - **T** = Time / sequence length (block_size, e.g., 8 characters in a row)
  - **C** = Channels (here = vocab_size, the prediction scores for next character)

  **What happens at** **self.token_embedding_table(idx)****?**
  idx is shape (B, T) — a batch of sequences, where each value is a token ID (integer).
  The embedding lookup says: "for each token ID, give me its row from the table."
	  idx = [[5, 2, 8, ...],    ← sequence 1 (T tokens)
	            [1, 7, 3, ...]]    ← sequence 2

  # For token 5 → grab row 5 from the table → gives vocab_size scores
  # For token 2 → grab row 2 from the table → gives vocab_size scores
  So you go from (B, T) integers → (B, T, C) scores. Each position now has a prediction: "what comes after me?"

**Loss function:**
- negative log likelihood loss - cross_entropy
**Learnings**:
**System commands**
- wget is a command to download or scrape files from world wide web(www). wget - World Wide Web Get
- !wget is used in Jupyter notebook because it is a python environment and wget is not a python code. So ! mark helps in temporarily breaking out of python and execute the command in system terminal and return you back to your notebook
	- - `!` → "Hey Python notebook, run the next part in the system terminal."
	- `wget` → "Use the GNU file downloader utility."
	- `https://...input.txt` → "Go to this URL and download the text file of Shakespeare's plays." [[1](https://pro.tecmint.com/wget-command-in-linux/)]
**Python commands:**
- sorted()
	- accepts any collection but always outputs list
- enumerate - iterate through list without having to maintain index on your own
	- for i,ch in enumerate(text): # i is index, ch in char
		print(i,ch)
**Pytorch nn module:**
	torch.nn module is PyTorch's built-in toolbox for building artificial neural networks.
	This saves engineers from writing complex linear algebra, matrix calculations and calculus equations. torch.nn provides pre-made bulding blocks that one could snap together like Lego pieces
	
	3 elements:
		1. Pre-built layers
			1. nn.Embedding - layer to convert token to vector spaces
			2. nn.Linear - dense neural network layer that perform math equation xW^T + b
		2. Loss functions
		3. Base blueprint 

?? Questions and to read

- why do we need to tokenize?
- what does tokenize mean?
    is encoding and decoding called tokenizer? 
- Google - SentencePiece
- OpenAI - tiktoken - BytePairEncoding tokenizer (BPE)
- is transformer a neural network? what do we call as transformer?
