/*  Memory search rules (logic programming part of the project).

    Facts (generated per place by memories/facts.py, never hand-edited):
      place(Place, Title).
      capture(Capture, Place, date(Y,M,D,H,Min)). one visit (video) of the place; several visits may share a day
      seen(Capture, Thing).                       a thing visible on that date
      clip(Clip, Capture, Start, End, Title).     a memory clip (seconds into the capture video)
      clip_tag(Clip, Tag).    clip_person(Clip, Person).

    We only state WHAT a memory, a change or a match is. Prolog's search does the looping and backtracking.
*/
:- dynamic place/2, capture/3, seen/2, clip/5, clip_tag/2, clip_person/2.

% ---- time -------------------------------------------------------------------------------------------------
% date(...) terms of one arity sort correctly in the standard order of terms (year, month, day, hour, minute).
before(D1, D2)    :- D1 @< D2.
not_after(D1, D2) :- D1 @=< D2.

capture_date(C, D) :- capture(C, _, D).
clip_date(Clip, D) :- clip(Clip, C, _, _, _), capture_date(C, D).

% C2 is the next capture of the same place after C1 (no capture in between).
next_capture(C1, C2) :-
    capture(C1, P, D1), capture(C2, P, D2), before(D1, D2),
    \+ ( capture(_, P, D3), before(D1, D3), before(D3, D2) ).

first_capture(C) :- capture(C, P, D), \+ ( capture(_, P, D0), before(D0, D) ).

% The capture that shows the place "as it was" on Date: the latest one not after Date.
as_of(Date, C) :-
    findall(D-C0, ( capture(C0, _, D), not_after(D, Date) ), L),
    msort(L, Sorted), last(Sorted, _-C).

% ---- things -----------------------------------------------------------------------------------------------
% A word names a thing if it is part of the thing's name: "wok" names black_wok and grey_wok.
names_thing(Word, Thing) :- seen(_, Thing), sub_atom(Thing, _, _, _, Word).
known_thing(Word, Thing) :- setof(T, names_thing(Word, T), Ts), member(Thing, Ts).

first_seen(Thing, C, D) :- findall(D0-C0, ( seen(C0, Thing), capture_date(C0, D0) ), L), msort(L, [D-C|_]).
last_seen(Thing, C, D)  :- findall(D0-C0, ( seen(C0, Thing), capture_date(C0, D0) ), L), msort(L, S), last(S, D-C).

% What changed from one capture to the next.
change(Thing, appeared, C2)    :- next_capture(C1, C2), seen(C2, Thing), \+ seen(C1, Thing).
change(Thing, disappeared, C2) :- next_capture(C1, C2), seen(C1, Thing), \+ seen(C2, Thing).
change(Thing, there_from_start, C) :- first_capture(C), seen(C, Thing).

% Difference between ANY two captures.
difference(C1, C2, added, Thing)   :- seen(C2, Thing), \+ seen(C1, Thing).
difference(C1, C2, removed, Thing) :- seen(C1, Thing), \+ seen(C2, Thing).

% Every change of one thing, in date order.
history(Thing, Events) :-
    findall(D-event(Kind, C), ( change(Thing, Kind, C), capture_date(C, D) ), L),
    msort(L, S), pairs_values(S, Events).

% ---- clips ------------------------------------------------------------------------------------------------
about(Clip, Word) :- clip_tag(Clip, T), sub_atom(T, _, _, _, Word).
about(Clip, Word) :- clip_person(Clip, Word).
about(Clip, Word) :- clip(Clip, _, _, _, Title), sub_atom_icasechk(Title, _, Word).

% A clip matches a search if it is about every word.
matches(Clip, Words) :- clip(Clip, _, _, _, _), forall(member(W, Words), about(Clip, W)).

in_date_order(Goal-Clip, Clips) :-
    findall(D-Clip, ( call(Goal), clip_date(Clip, D) ), L), msort(L, S), pairs_values(S, Cs), list_to_set(Cs, Clips).

search(Words, Clips)    :- in_date_order(matches(Clip, Words)-Clip, Clips).
clips_of(Person, Clips) :- in_date_order(clip_person(Clip, Person)-Clip, Clips).
clips_on(C, Clips)      :- in_date_order(clip(Clip, C, _, _, _)-Clip, Clips).
