22.8.26

1. **Loaded a pretrained AI model called RemoteCLIP.** Think of this model as a black box that has already been trained (by someone else, on millions of images) to understand satellite/aerial photos and match them with descriptions. You didn't train anything — you just downloaded this "brain" and loaded it into your script.

2. **Fed it one image** (`beach_203.jpg`) **and asked it to convert that image into a list of 512 numbers.** That's what "embedding" means — turning an image into a big list of numbers that captures "the meaning" of what's in the image. You can't interpret these 512 numbers yourself, but the model can.

3. **Fed it two sentences** — "a sandy beach" and "a dense forest with trees" — and asked it to convert *each sentence* into its own list of 512 numbers, using the same model.

4. **Compared the numbers.** It measured how "close" the image's number-list was to each sentence's number-list. Closer = more similar in meaning. It found the beach photo's numbers were closer to the "sandy beach" sentence's numbers than to the "forest" sentence's numbers.

**The result (0.316 vs 0.167) proves:** this model can genuinely tell that a beach photo matches "a sandy beach" better than it matches "a dense forest" — without you teaching it anything. That's the entire foundational skill your whole project depends on.

## Why this matters — what problem are we actually solving?

The end goal: you type a sentence into a search box, and the app shows you the satellite photos that match that sentence — like Google Images, but for satellite photos, using meaning instead of filenames.

Right now, we've only proven the model *can* compare 1 image to 2 sentences, by hand, in a test script. That's not a search engine yet — it's just proof the core trick works.

## What's next, and why

To make this an actual **search engine**, we need to flip the direction: instead of "here's 1 image, compare it to a few sentences," we need "here's 1 sentence, compare it against **all ~10,000 images** and find the best matches."

To do that fast, we can't re-run the model on all 10,000 images every single time someone types a search — that'd be way too slow. So instead:

- **Step A (do once, takes a while):** Run all ~10,000 images through the model *one time*, get each one's 512-number list, and save all those lists to a file on disk. This is called "building the index" or "embedding the dataset."
- **Step B (happens every time someone searches):** When you type a sentence, convert *just that sentence* into its own 512-number list (fast, instant), then compare it against the 10,000 saved lists from Step A to find the closest matches.

21.9.2026

first tried loading the model, and then converted the image and the tokenised text into embeddings, then normalised them and then dotted them which is basically finding the cosine between them and then judged the cosine similarity for varies prompts and varies images.

the image - prompt cosine similarities for a few images is as follows:

## RESULTS FOR CHECKING WITH IMAGE VIADUCT_276.JPG WHICH IS A ROUNDABOUT
The score for the text input: a photo of an airport is: 0.14588508009910583
The score for the text input: a photo of a plane on a runway is: 0.062271878123283386
The score for the text input: a photo of a forest is: 0.09243309497833252
The score for the text input: a picture of a  ground is: 0.1739743947982788
The score for the text input: a scenic river with a brige is: 0.12662789225578308
The score for the text input: a brigdge is: 0.16943809390068054
The score for the text input: a river is: 0.13012941181659698
The score for the text input: a roads  is: 0.2650865912437439
The score for the text input:  roundabout is: 0.29577386379241943
The score for the text input: network fo roads is: 0.2597818970680237

## RESULTS FOR CHECKING WITH IMAGE 00880.JPG WHICH IS A RIVER BRIDGE 
The score for the text input: a photo of an airport is: 0.14858919382095337
The score for the text input: a photo of a plane on a runway is: 0.09958380460739136
The score for the text input: a photo of a forest is: 0.04585348814725876
The score for the text input: a picture of a  ground is: 0.1626560389995575
The score for the text input: a scenic river with a brige is: 0.25719720125198364
The score for the text input: a brigdge is: 0.22355571389198303
The score for the text input: a river is: 0.2128978967666626
The score for the text input: a roads  is: 0.18867459893226624
The score for the text input:  roundabout is: 0.1447007656097412
The score for the text input: network fo roads is: 0.1772446185350418


## THE JSON STRUCTURE FOR THE IMAGES: ( PARSED UNTIL CHAR 12470775 CUZ ITS REPEATED)
` <class 'dict'> `
dict_keys(['images', 'dataset'])
[{'filename': 'airport_1.jpg',
 'imgid': 0,
  'sentences': [
    
    {'tokens': ['many', 'planes', 'are', 'parked', 'next', 'to', 'a', 'long', 'building', 'in', 'an', 'airport'],
     'raw': 'many planes are parked next to a long building in an airport .', 'imgid': 0, 'sentid': 0}, 

     {'tokens': ['many', 'planes', 'are', 'parked', 'next', 'to', 'a', 'long', 'building', 'in', 'an', 'airport'], 
     'raw': 'many planes are parked next to a long building in an airport .', 'imgid': 0, 'sentid': 1}, 

     {'tokens': ['many', 'planes', 'are', 'parked', 'next', 'to', 'a', 'long', 'building', 'in', 'an', 'airport'], 
     'raw': 'many planes are parked next to a long building in an airport .', 'imgid': 0, 'sentid': 2},

      {'tokens': ['many', 'planes', 'are', 'parked', 'next', 'to', 'a', 'long', 'building', 'in', 'an', 'airport'],
       'raw': 'many planes are parked next to a long building in an airport .', 'imgid': 0, 'sentid': 3},

      {'tokens': ['many', 'planes', 'are', 'parked', 'next', 'to', 'a', 'long', 'building', 'in', 'an', 'airport'],
       'raw': 'many planes are parked next to a long building in an airport .', 'imgid': 0, 'sentid': 4}],
      
       'split': 'train', 'sentids': [0, 1, 2, 3, 4]}]

