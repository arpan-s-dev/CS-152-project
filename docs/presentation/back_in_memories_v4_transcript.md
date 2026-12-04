# Back in Memories: transcript to speak

About 9 minutes 40 seconds. Read at a calm pace. Text in [brackets] is an action, not something to say.

## Slide 1. Title

*0:00 to 0:15 (15 s)*

Hi, I'm Arpanjeet. My project is Back in Memories. It lets you walk back into a place, just as it was, from ordinary phone video. The picture on the right is a 3D render, not a photo.

## Slide 2. Photos keep a moment. Not the place.

*0:15 to 1:05 (50 s)*

We take photos to remember places. But a photo shows one angle, and a video follows one path. You can't walk around inside them, and you can't put two visits side by side to see what changed.

That matters to a lot of people: families before a home is sold, construction teams checking progress every week, landlords and tenants at move-in and move-out, and insurers after damage.

Here is a coat rack in our student lounge, in two frames from my phone video. On the first visit it held safety jackets, with a wet floor sign next to it. Six days later, the rack was empty.

My aim: from ordinary phone video, rebuild every visit as a 3D scene, all in one shared space, on one laptop.

## Slide 3. Demo: walking through the lounge over time

*1:05 to 2:15 (70 s) LIVE: start demo.cmd before you begin*

Let me show you.

[Open the student lounge] This is the lounge as a 3D scene. I can walk anywhere.

[Drag the slider back] Now I slide from the second visit back to the first, at dusk. It's the same spot, because every visit shares one space.

[Click a memory clip] This is a memory clip, placed where it was filmed.

[Type: what changed between v1 and v4] And now I ask what changed. Prolog answers: the safety jackets and the wet floor sign are gone.

If the live demo fails, play the time-lapse video instead.

## Slide 4. One lounge, three visits, filmed three ways

*2:15 to 3:05 (50 s)*

I filmed one student lounge on three visits, each in a different way. The first visit was quick walk-throughs, with the phone pointed straight ahead. The second, six days later, was a careful scan along every wall. The third used my capture app.

My first pipeline gave good renders on short, close-up clips, like this sample kitchen. But it was limited in the lounge. The room is large, plain and glossy, and each quick walk saw it from one direction. The camera guesses were off, so many matches were thrown away. The weakest walk scored only 15 dB.

## Slide 5. From the first pipeline to the final one

*3:05 to 4:15 (70 s)*

Here is what changed from the first pipeline to the final one.

Instead of trusting the neural network's guesses, COLMAP now works out every camera with Structure from Motion. It finds the same points in many photos and solves where each camera stood. Every pair of photos gets compared on the GPU, and a more sensitive search finds points on plain walls.

The careful room scan works as a bridge. It overlaps every quick walk-through, so all of them land in one space. Training runs four times longer, and bad cameras are dropped. And the capture app tells you where the weak spots are while you film, like this real tip from my walk.

PSNR measures how close a render is to a real photo the model never saw. Higher is better. Look at the same coat rack: the first pipeline gave a blur, and the final one shows the jackets and the sign.

## Slide 6. The whole system: from phone video to a 3D place

*4:15 to 5:00 (45 s)*

Here is the whole system as it works today. A phone video, or a walk with my capture app, goes into a Python pipeline. It picks sharp frames, works out where the camera was, and trains a 3D scene for each visit. Then it cleans the scene and exports it.

A small Python server sends the files to the browser and passes questions to Prolog.

Each tool has one job. A neural network makes a first guess of the camera positions, COLMAP makes them exact, gsplat builds the scene, and Spark draws it in the browser. Everything runs on my own laptop.

## Slide 7. A million soft blobs, and the stray ones

*5:00 to 6:05 (65 s)*

What is the 3D scene actually made of? About a million tiny, soft, coloured blobs, called Gaussians. Each one has a place, a shape, a see-through level and a colour. The computer keeps adjusting them until pictures of them match the real photos.

Sometimes it leaves stray blobs in empty air. These are floaters. You can't see them from where the photos were taken. But from a new angle they look like smoke or streaks, like in this example from a research paper.

I remove three kinds: haze, long needles, and blobs far from every camera. I keep a rule only if the picture stays as sharp. Then the blobs go into a small file that streams fast to the browser, with the dates and objects in a JSON file next to it.

## Slide 8. Object detection: one object, counted once

*6:05 to 6:45 (40 s)*

To find what changed, I use a small vision model, Grounding DINO Tiny. I give it a render of the room and a list of names, like chair, table and fridge, and it returns boxes with names.

One chair shows up in many views, so I place every box in 3D, using the camera position and the nearest surface in the box. Boxes of the same object that land close together, in at least two views, become one object.

This table shows the counts for the three visits.

## Slide 9. One paradigm for each job

*6:45 to 7:55 (70 s)*

Now the programming paradigms, the core of this course. Each part uses the paradigm that fits it.

Picking frames is functional and lazy. A video is a stream, so a generator keeps the sharpest frame in each window, and memory stays flat for any length.

The pipeline is function composition: a fold over stages. Each stage returns Ok or Err, so the first error stops everything and names the stage. Data is immutable: every change makes a new value, and the viewer has one reducer for every update.

The memory search is logic programming. "Appeared" is a relation, here as a Prolog rule, and backtracking finds every answer. Side effects like the GPU and files live in one thin imperative shell, and object-oriented libraries stay at the edges.

When I wrote the frame picker as a class, it took 22 lines instead of 5, and it hid a real bug: a shared list leaked frames between videos.

## Slide 10. What improved, and what still limits it

*7:55 to 8:45 (50 s)*

What made it better: better camera positions, four times longer training, and dropping bad cameras, which lifted the app-guided walk from 18 to 21 dB.

There are limits. Footage matters most: the third visit scores 19 to 21 dB, against 27 to 29 for the best walks of the first two. Only spots that were filmed come out sharp, people blur, and windows create fake geometry.

And I built all of this on my own laptop with an 8 gigabyte GPU. That meant half resolution, one job at a time, and the smaller models. A stronger GPU and larger models would give sharper scenes and better detection.

## Slide 11. How it compares, and what I would add

*8:45 to 9:40 (55 s)*

How does this compare with what's on the market? OpenSpace is used on construction sites: you walk with a 360 camera, and it pins photos to a floor plan so you can compare two dates side by side. Polycam turns one capture into a 3D scan.

Both run in the cloud, and neither checks which equipment or objects changed between visits. Mine runs on my own machine and keeps every visit in one 3D space. It isn't better on picture quality or ease of use yet.

Next, I'd add automatic change detection with a better 3D check, use the phone's tracking to place the cameras, a one-click app, iPhone support, and several phones at one event.

Thank you. I'm happy to take questions.

