"""
Text Generation Module for Hotel Review Topic Extraction

This module provides functionality to extract topics from hotel review text using
a pre-trained language model. It uses transformer-based models to analyze token
patterns and generate meaningful topic labels for review content.
"""

import os
# Disable tokenizers parallelism to avoid threading conflicts
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
from scr.config import config
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import Optional
import threading
import time
import sqlite3
from sqlitedict import SqliteDict


# Thread-local storage for database connections
_tls = threading.local()


class TextGenerator:
    """
    A class for generating topics from hotel review text using language models.
    """
    def __init__(self):
        """
        Initialize the TextGenerator with pre-trained models.
        """

        # Load pre-trained tokenizer with fast tokenization for better performance
        self.tokenizer = AutoTokenizer.from_pretrained(config.LLM_MODEL_PATH, use_fast=True)

        # Configure padding token - use EOS token if pad token is not available
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Use left-side padding for causal language models (better for generation)
        self.tokenizer.padding_side = "left"

        # Load pre-trained causal language model with configured precision
        self.model = AutoModelForCausalLM.from_pretrained(config.LLM_MODEL_PATH, dtype=config.dtype)
        
        # Move model to configured device (CPU/GPU) and set to evaluation mode
        self.model.to(config.device)
        self.model.eval()  # Disable dropout and batch normalization for inference

    # Private Methods for Topic Caching

    def _get_db(self) -> SqliteDict:
        """
        Get thread-local SQLite database connection for topic caching.
        """
        db = getattr(_tls, "db", None)
        if db is None:
            _tls.db = SqliteDict(
                config.TOPIC_CACHE,
                autocommit=True,
                journal_mode="WAL",  # Write-Ahead Logging for better concurrency
                timeout=15.0,        # 15-second timeout for operations
            )
            db = _tls.db
        return db

    def _db_get(self, k: str) -> Optional[str]:
        """
        Retrieve a cached topic from the database.
        
        Args:
            k: Token string to look up in the topic cache
            
        Returns:
            Cached topic if found, None otherwise
        """
        return self._get_db().get(k)

    def _db_set(self, k: str, v: str) -> None:
        """
        Store a topic in the database cache with retry logic.

        Args:
            k: Token string to cache
            v: Generated topic for the tokens
        """
        for i in range(5):  # Retry up to 5 times
            try:
                self._get_db()[k] = v
                return
            except sqlite3.OperationalError as e:
                if "locked" in str(e).lower():
                    # Exponential backoff: 0.05, 0.10, 0.15, 0.20, 0.25 seconds
                    time.sleep(0.05 * (i + 1))
                    continue
                raise  # Re-raise if not a locking error

    def _close_thread_db(self) -> None:
        """
        Close the thread-local database connection.
        """
        db = getattr(_tls, "db", None)
        if db is not None:
            db.close()
            delattr(_tls, "db")

    def get_topics_from_token_list(self, tokens_list: list[str]) -> list[str]:
        """
        Generate topics for a list of token strings using a two-pass strategy.

        1. First pass: Use detailed prompt template for initial topic generation
        2. Second pass: Use simplified template for tokens that failed first pass
        
        Args:
            tokens_list: List of comma-separated token strings to process
            
        Returns:
            List of generated topic strings (same order as input)
        """
        
        def _build_prompt(tokens_str: str, template) -> list[dict]:
            """Build a chat prompt from tokens and template."""
            prompt = [m.copy() for m in template]
            prompt[1]["content"] = tokens_str
            return prompt

        def _encode_batch(chat_prompts: list[list[dict]]):
            """Encode a batch of chat prompts for model input."""
            prompt_texts = [
                self.tokenizer.apply_chat_template(
                    p, add_generation_prompt=True, tokenize=True, padding=True, return_tensors='pt'
                ).to(config.device)
                for p in chat_prompts
            ]
            return prompt_texts

        def _run_llm_pass(tokens, template, max_new_tokens=350):
            """Run LLM generation pass on a batch of tokens."""
            inputs = _encode_batch([_build_prompt(p, template) for p in tokens])
            results = []
            
            for i, p in enumerate(inputs):
                with torch.inference_mode():
                    outputs = self.model.generate(
                        p,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,  # Deterministic generation
                        eos_token_id=self.tokenizer.eos_token_id,
                    )
                result = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
                results.append(result)
            return results

        # Initialize result tracking
        results = []
        idxs_p1 = []    # Indices for first pass
        prompts_p1 = [] # Prompts for first pass
        idxs_p2 = []    # Indices for second pass
        prompts_p2 = [] # Prompts for second pass

        # Phase 1: Check cache and prepare first pass
        for i, tokens in enumerate(tokens_list):
            cached = self._db_get(tokens)
            if cached is not None:
                results.append(cached)
                # Cache hit - no LLM call needed
            else:
                results.append(None)  # Placeholder for LLM result
                prompts_p1.append(tokens)
                idxs_p1.append(i)

        # Phase 2: First pass - detailed topic generation
        if prompts_p1:
            outputs = _run_llm_pass(prompts_p1, config.topic_prompt_template_big, max_new_tokens=200)

            for i, output in zip(idxs_p1, outputs):
                if "</think>" in output:
                    # Successful generation - extract topic after thinking
                    results[i] = output.split("</think>")[-1].strip()
                    if str(results[i]).upper() != "UNKNOWN" and results[i] != "Unknown" and results[i] != "Topic":
                        self._db_set(tokens_list[i], results[i])
                else:
                    # Failed generation - prepare for second pass
                    idxs_p2.append(i)
                    # Extract partial reasoning for second pass
                    additional_info = '.'.join(output.split("<think>")[1].split('.')[4:-1])
                    prompts_p2.append(tokens_list[i] + '\nAdditional Info to words provided:\n' + additional_info + " /no_think")
                    results[i] = "UNKNOWN"

        # Phase 3: Second pass - simplified topic generation
        if prompts_p2:
            outputs = _run_llm_pass(prompts_p2, config.topic_prompt_template_small, max_new_tokens=50)

            for i, output in zip(idxs_p2, outputs):
                if "</think>" in output:
                    # Successful generation in second pass
                    results[i] = str(output.split("</think>")[-1].strip()).title()
                    if str(results[i]).upper() != "UNKNOWN" and results[i] != "Unknown" and results[i] != "Topic":
                        self._db_set(tokens_list[i], results[i])
                else:
                    # Final fallback
                    results[i] = "UNKNOWN"

        return results

    def get_topics_from_tokens(self, tokens: str) -> str:
        """
        Generate a topic from a single token string using two-pass strategy.
        """
        # Prepare initial prompt with detailed template
        prompt = config.topic_prompt_template_big.copy()
        prompt[1]["content"] = tokens

        # Check cache first to avoid redundant LLM calls
        cached = self._db_get(tokens)
        if cached is not None and cached.upper() != 'UNKNOWN':
            print(f"Topic for tokens '{tokens}' -> '{cached}' (cached)")
            return cached

        # First pass: Detailed topic generation
        inputs = self.tokenizer.apply_chat_template(
            prompt,
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt"
        ).to(config.device)

        with torch.inference_mode():
            outputs = self.model.generate(
                inputs,
                max_new_tokens=150,  # Generous token limit for detailed reasoning
                do_sample=False,     # Deterministic generation
                eos_token_id=self.tokenizer.eos_token_id,
            )

        result = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        # Check if first pass was successful (contains thinking delimiter)
        if "</think>" not in result:
            # Second pass: Simplified topic generation with additional context
            prompt = config.topic_prompt_template_small.copy()
            
            # Extract partial reasoning from first pass for context
            additional_info = result.split("<think>")[1] if "<think>" in result else ""
            try:
                additional_info = str('.'.join(additional_info.split('.')[4:-1])).replace('\n', ' ').replace('  ', ' ')
            except:
                additional_info = additional_info.split("</think>")[0]
            prompt[1]["content"] = tokens + '\nAdditional Info to words:\n' + additional_info + "\n/no_think"
            #print(prompt[1]["content"]+'\n********')

            inputs = self.tokenizer.apply_chat_template(
                prompt, 
                add_generation_prompt=True, 
                tokenize=True,
                return_tensors="pt"
            ).to(config.device)
            
            with torch.inference_mode():
                outputs = self.model.generate(
                    inputs,
                    max_new_tokens=10,  # Short generation for simple template
                    do_sample=False,
                    eos_token_id=self.tokenizer.eos_token_id,
                )
            
            result = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # Final fallback if second pass also fails
            if "</think>" not in result:
                result = "UNKNOWN"
        
        # Extract the final topic (content after thinking delimiter)
        result = str(result.split("</think>")[-1].strip()).title()
        print(f"LLM Topic for tokens '{tokens}' -> '{result}'")
        
        # Cache successful results for future use
        if result and result.upper() != "UNKNOWN" and result != "Unknown" and result != "Topic":
            self._db_set(tokens, result)
            
        return result

    def get_topics_from_depheased_string_list(self, texts: list[str]) -> list[str]:
        """
        Extract unique topics from a list of de-phrased text strings.
        """
        result = []
        
        for sent in texts:
            # Filter tokens: keep only those longer than 2 characters
            tokens = [s for s in sent.split() if len(s) > 2]
            
            # Process only sentences with reasonable token count (6-14 tokens)
            if len(tokens) > 5 and len(tokens) < 15:
                # Create comma-separated, sorted, deduplicated token string
                tokens = ','.join(sorted(list(set(tokens))))
            else:
                continue  # Skip sentences that are too short or too long
            
            # Generate topic from processed tokens
            output = self.get_topics_from_tokens(tokens)
            
            # Filter and add valid topics
            if (output is not None and 
                output != "UNKNOWN" and
                output.title() != "Unknown" and
                output != 'topic' and
                output != "Topic" and
                output.lower() not in ['hotel', 'statue', 'statue liberty', 'room'] and
                output not in result):  # Ensure uniqueness
                result.append(output)
                
        return result

    def add_topics_to_db(self) -> None:
        """
        Load topic mappings from a file and add them to the database cache.
        """
        try:
            with open(config.TOPIC_LIST, "r") as f:
                lines = f.readlines()
        except FileNotFoundError:
            print("Warning: topic_list.txt not found. Skipping topic database initialization.")
            return
            
        print(f"Adding {len(lines)} topic mappings to database from topic_list.txt...")
        
        added_count = 0
        skipped_count = 0
        
        for line_num, line in enumerate(lines, 1):
            line = line.strip()
            if not line or '->' not in line:
                continue
                
            try:
                # Parse the line: "tokens -> topic"
                tokens, topic = line.split('->', 1)  # Split on first occurrence only
                tokens = tokens.strip()
                topic = topic.strip()
                
                # Filter out generic or unwanted topics
                if (topic.lower() in ['unknown', 'topic', 'hotel', 'room', 'service', 'food'] or
                    topic == 'UNKNOWN' or 
                    topic == '[]' or
                    not tokens or 
                    not topic):
                    skipped_count += 1
                    continue
                
                # Add valid mapping to database
                self._db_set(tokens, topic)
                added_count += 1
                
            except ValueError as e:
                print(f"Warning: Malformed line {line_num}: {line}")
                skipped_count += 1
                continue
        
        print(f"Successfully added {added_count} topics to database")
        print(f"Skipped {skipped_count} invalid or generic entries")

if __name__ == "__main__":
    """
    Example usage and testing of the TextGenerator class.
    """
    
    print("=== Text Generation Demo ===\n")

    # Initialize the text generator
    print("Initializing TextGenerator...")
    text_gen = TextGenerator()
    print("TextGenerator initialized successfully\n")

    cleansed_sent_list = [
        ("breakfast buffet offered fresh fruit and pastries"),
        ('The sheets were stained, the shower had no hot water, and the front desk never followed up.'),
        ("nice hotell expensived parking got good deals stay hotel anniversary, arrived late evening took advice previous reviews did valet parking, check quick easy"),
        ('The room was clean and the bed was fine. Breakfast was basic, but it was okay for one night.'),
        ("unique, great stay, wonderful time hotel monaco, location excellent short stroll main downtown shopping area"),
        ('We two different rooms different rooms during our stay. The first room was in the North tower, which was quite inconvenient. You have to go through the conference area to get to the north elevators.'),
    ]



    # Sample cleansed sentences for topic extraction
    # cleansed_sent_list = [
    #     "room clean spacious bed comfortable",
    #     "dirty restaurant parking lot noisy experience",
    #     "friendly staff helpful carpet stay",
    #     "stay hotel week organization annual conference",
    #     "pool area beautiful clean water",
    #     "breakfast buffet variety fresh food"
    # ]

    print("=== Topic Extraction from De-phrased Strings ===")
    print("Input sentences:")
    for i, sent in enumerate(cleansed_sent_list, 1):
        print(f"  {i}. {sent}")
    
    print("\nExtracting topics...")
    topics = text_gen.get_topics_from_depheased_string_list(cleansed_sent_list)
  
    print(f"\nExtracted Topics ({len(topics)} unique):")
    for i, topic in enumerate(topics, 1):
        print(f"  {i}. {topic}")

    # # Demonstrate individual token processing
    # print("\n=== Individual Token Processing ===")
    # test_tokens = [
    #     "clean,room,spacious,bed",
    #     "staff,friendly,helpful,service",
    #     "pool,water,clean,swimming",
    #     "breakfast,food,variety,buffet"
    # ]
    
    # for tokens in test_tokens:
    #     topic = text_gen.get_topics_from_tokens(tokens)
    #     print(f"Tokens: {tokens} -> Topic: {topic}")

    # # Demonstrate batch processing
    # print("\n=== Batch Token Processing ===")
    # batch_topics = text_gen.get_topics_from_token_list(test_tokens)
    # print("Batch results:")
    # for tokens, topic in zip(test_tokens, batch_topics):
    #     print(f"  {tokens} -> {topic}")

    # Demonstrate database loading (if file exists)
    print("\n=== Database Loading Demo ===")
    try:
       text_gen.add_topics_to_db()
    except Exception as e:
       print(f"Note: Could not load topic database: {e}")

    print("\n=== Demo Complete ===")

    # Commented out sections for reference:
    """
    # Example batch processing with test tokens
    test_tokens = [
        "engine, mug, noise, room, window, street, traffic",
        "empire state building, liberty, statue, statue liberty, island, new york, ferry, ellis",
        "great, pool, clean, car, grass",
        "friendly, staff, helpful, carpet, stay",
        "clean, spacious, bed, at, off",
        "dirty, restaurant, parking, lot, noisy, experience",
    ]
    
    for topic in text_gen.get_topics_from_token_list(test_tokens):
        print(f"Topic: {topic}")
    
    # Example processing of review data
    df = pd.read_csv(config.ASPECT_REVIEWS_FILE)
    print("Loaded reviews:", df.shape)
    
    df = df.copy()[:5]
    cols = ['Service', 'Cleanliness & Maintenance', 'Location', 'Amenities', 'Value', 'Food']
    
    for i, r in df[cols].astype(str).iterrows():
        print(f"\\nRow {i}: ", end='')
        for c in cols:
            v = r[c].strip()
            if not v or v.lower() in ('nan', 'none'):
                continue
            v = v if isinstance(v, str) else ast.literal_eval(v)
            
            tokens = (','.join(sorted(list(set(str(de_phrase_single(normalize_and_cleanse_single(v))).split())))))
            print(text_gen.get_topics_from_tokens(tokens), end=', ')
        print()
    """


