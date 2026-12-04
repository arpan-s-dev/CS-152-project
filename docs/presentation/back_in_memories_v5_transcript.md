# Back in Memories: transcript to speak

About 13 minutes 5 seconds. One idea per line. Pause at each bullet.
Bold text in [brackets] is an action, not something to say.

## Slide 1. Title

*0:00 to 0:30*

- Hi everyone. I'm Arpanjeet.

- Think of a place that matters to you. Maybe your childhood home, or a classroom you loved.
- Now imagine you could walk back into it, exactly as it was.

- That's what my project does. It's called Back in Memories.
- It takes ordinary phone video and turns it into a 3D place you can walk through again.

- And the picture behind me? It isn't a photo. It's a 3D render.

## Slide 2. Photos keep a moment. Not the place.

*0:30 to 2:10*

- We all take thousands of photos. But a photo only saves one angle.
- A video is a little better. But it still only saves the path the camera took.
- So you can't step inside and look around. And you can't put two visits side by side.

- That brings me to my problem statement.
- There is no way to visit a place that no longer exists.
- What I want is for it to feel like going back into a memory.

- And this matters to a lot of people.
  - A family could walk through their home one last time before it's sold.
  - A construction team could step back into the site from any week of the build.
  - A landlord and a tenant could compare the room at move-in and at move-out.
  - An insurance claim could show exactly how a room looked before the damage.
  - A school could keep its old building after a renovation changes it.

- Let me give you a real example from our own lounge.
- On the first visit, this coat rack held safety jackets and a wet floor sign.
- Six days later, it was empty. That moment was gone.

- So my goal was simple to say, but hard to build.
- One 3D scene for each visit, all lined up in the same space, all from normal phone video.
- Rather than just tell you about it, let me show you.

## Slide 3. Demo: walking through the lounge over time

*2:10 to 3:20*  
**LIVE: start demo.cmd before you begin**

**[Live demo: you lead this part.]**

## Slide 4. One lounge, three visits, filmed three ways

*3:20 to 4:10*

- So how did I get there? It all started with one student lounge and three visits.
- And each visit was filmed in a different way.

- On the first visit, I did quick walk-throughs with the phone pointed straight ahead.
- Six days later, I came back and did a slow, careful scan along every wall.
- Two weeks later, I filmed a walk guided by my own Android app.

- Now, my first pipeline worked really well on short, close-up clips, like this kitchen.
- But the lounge was a completely different story.
- The weakest walk scored only 15 dB on my picture score, and higher is better.
- Before I explain what went wrong, let me show you how the whole system fits together.

## Slide 5. The whole system: from phone video to a 3D place

*4:10 to 5:15*

- Here is the whole system, from your phone all the way to your browser.
- It starts with a phone video, or a walk with my Android app.

- First, the video is cut into frames, and only the sharpest frame from each short stretch is kept.
- Next, the system works out exactly where the camera stood for every frame.
- Then gsplat uses those positions to train a 3D scene for each visit.
- After that, stray blobs are cleaned out, and the scene is saved as a small file for the web.

- Alongside that, object detection finds things like chairs and tables.
- A small Python server sends everything to the browser and passes your questions to Prolog.
- And finally, the browser draws the scene with three.js and Spark.

- The best part is that all of this runs on one laptop.
- But that second step, finding where the camera stood, is where everything went wrong.

## Slide 6. The hardest part: joining the visits, and how I fixed it

*5:15 to 7:10*

- This was the hardest part of the whole project.
- Before the computer can build anything, it needs to know where the camera stood for every single frame.
- My first pipeline asked a neural network called Depth Anything 3 to guess those positions.
- Then COLMAP was supposed to refine them.

- But in the lounge, that just didn't work.
- Each quick walk only looked one way, and the walks used two different lenses.
- On top of that, the room is big, plain and glossy, so there is very little to match.
- So the guesses were off, and COLMAP threw away most of the matches.
- In the end, my walks barely joined into one space.

- So I had to rethink the approach.
- I switched to Structure from Motion, or SfM for short.
- SfM finds the same points in many photos.
- As the camera moves, those points shift. And from that shift, SfM works out where each camera stood.

- Then the careful scan became the key. It acted as a bridge.
- Because it saw every wall from many angles, it shares points with every quick walk.
- That tied 1,901 of 1,990 frames into one space.

- And to make sure future captures don't leave gaps, I built a Kotlin app for Android that shows weak spots while you film.

- But how do I know it really worked? I use a score called PSNR.
- I hide every eighth photo from training, render that same view, and compare the two.
- Higher is better, and every walk gained about 6 dB.
- You can see it on the right. The coat rack went from a blur to sharp.

## Slide 7. A million soft blobs, and the stray ones

*7:10 to 8:25*

- So what is this 3D scene actually made of?
- It's about a million tiny, soft, coloured blobs, called Gaussians.
- Each blob has a position, a shape, a colour, and a level of see-through.

- So how do they end up looking like a real room?
- Training starts from the points SfM found.
- Then it renders a picture from a real camera's spot and compares it with the real photo.
- Every blob gets nudged a little to make that difference smaller.
- And it repeats that 30,000 times, until the render looks like the photo.

- But training isn't perfect. Sometimes it leaves stray blobs floating in empty air.
- These are called floaters.
- From where the cameras stood, you can't see them at all.
- But move to a new angle, and they look like smoke or streaks, like in this example from a research paper.

- So I clean out three kinds: faint haze, long thin needles, and blobs far from every camera.
- And I only keep a cleaning rule if the hidden test photos stay just as sharp.

## Slide 8. Object detection: one object, counted once

*8:25 to 9:30*

- Now, a 3D scene is great. But I also wanted it to tell me what changed.
- For that, I use a small vision model called Grounding DINO Tiny.
- I give it a render of the room and a list of words, like chair, table and fridge.
- It then draws a box around each object it finds.
- Each box gets a name, and a score for how sure the model is.
- I only keep boxes that score 0.35 or more.

- But here's the tricky part. One chair shows up in many renders.
- If I just counted boxes, the same chair would be counted again and again.
- So I place each box in 3D, at the nearest surface inside it.
- Boxes with the same name that land close together, in at least two views, become one object.
- That way, each object is counted only once.

- This table shows the counts for the first two visits.

## Slide 9. Programming paradigms

*9:30 to 10:40*

- Now let me show you how the CS 152 paradigms shaped my code.
- The code on the left is shortened from the real project.

- First, functional programming. The core functions are pure, so the same input always gives the same output.
- The frame picker is a lazy generator, so a long video never has to sit in memory all at once.

- Next, higher-order functions. Functions like map, reduce and groupby take other functions as input.

- Then immutability. Nothing is changed in place, and every step returns a new value.

- That makes function composition easy. The pipeline is a chain of stages, and reduce runs them in order.
- If any stage fails, the error is passed along, and the run stops right there.

- To answer "what changed", I used logic programming. "Appeared" is a Prolog rule, and backtracking finds every answer.

- And finally, imperative code. The GPU tools and file writes are kept in one thin outer layer.

## Slide 10. What improved, and what still limits it

*10:40 to 11:50*

- So, did all of this work? Mostly, yes.
- Three things made the biggest difference.
- The camera positions got better, training ran four times longer, and I dropped the bad cameras.
- Dropping bad cameras alone lifted the app-guided walk from 18 to 21 dB.

- But I want to be honest about the limits.
- The footage matters most. The third visit scores 19 to 21 dB, while the best walks of the first two score 27 to 29.
- Only the spots that were filmed come out sharp, and people in the shot come out blurred.

- It also needs much more computing power than I had.
- My laptop GPU has only 8 gigabytes, so I trained at half resolution, one job at a time, with smaller models.

- And it needs much more time.
- One rebuild of the lounge takes hours. Matching every pair of photos alone takes about two hours.
- Then training adds about half an hour for each visit.

## Slide 11. How it compares, and what I would add

*11:50 to 13:05*

- So how does this compare with what's already out there?
- OpenSpace is used on construction sites. You walk with a 360 camera, and it pins photos to a floor plan, so you can compare two dates.
- Polycam turns a single capture into a 3D scan.

- Both are great tools. But both run in the cloud.
- And neither one checks which equipment or objects changed between visits.
- Mine runs on my own machine, and it keeps every visit in the same 3D space.
- To be fair, it isn't better on picture quality or ease of use yet.

- With more time, I would add better automatic change detection.
- I would use the phone's own tracking to place the cameras, and turn it into a one-click app.
- I would also add iPhone support, and let several phones capture one event together.

- Because in the end, this project is about one thing.
- It lets you walk back into a place, even after it's gone.

- Thank you. I'm happy to take your questions.

