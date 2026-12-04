/*  JSON entry point:   echo '{"query":"search","words":["wok"]}' | swipl api.pl -- facts.pl
    The request is read as DATA (a JSON dict), never as Prolog code, so user text cannot inject goals.
    Facts are read term by term and asserted; directives in the facts file are ignored. */
:- use_module(library(http/json)).
:- use_module(library(pairs)).
:- use_module(library(lists)).
:- use_module(library(apply)).
:- ensure_loaded(memories).
:- initialization(main, main).

main :-
    current_prolog_flag(argv, [Facts|_]),
    load_facts(Facts),
    json_read_dict(user_input, Req, [value_string_as(string)]),
    (   catch(answer(Req, Ans), E, (message_to_codes_safe(E, Msg), Ans = _{error: Msg}))
    ->  true
    ;   Ans = _{error: "no answer"}
    ),
    json_write_dict(user_output, Ans, [width(0)]), nl.

message_to_codes_safe(E, Msg) :- format(string(Msg), "~q", [E]).

load_facts(File) :-
    setup_call_cleanup(open(File, read, S), read_facts(S), close(S)).
read_facts(S) :-
    read_term(S, T, []),
    (   T == end_of_file -> true
    ;   ( T = (:- _) -> true ; assertz(T) ), read_facts(S)
    ).

% ---- conversions --------------------------------------------------------------------------------------------
% Visits are date(Y,M,D,H,Min); a visit with no known time of day has H = Min = 0 and prints as a plain date.
two(N, S) :- format(string(S), "~|~`0t~d~2+", [N]).
date_string(date(Y,M,D), S) :- !, date_string(date(Y,M,D,0,0), S).
date_string(date(Y,M,D,0,0), S) :- !, two(M, Ms), two(D, Ds), format(string(S), "~d-~s-~s", [Y, Ms, Ds]).
date_string(date(Y,M,D,H,Mi), S) :- two(M, Ms), two(D, Ds), two(H, Hs), two(Mi, Mis),
                                    format(string(S), "~d-~s-~sT~s:~s", [Y, Ms, Ds, Hs, Mis]).
% "2026-11-18" means the END of that day (so "as of" a day includes every visit on it); "2026-11-18T17:30" is exact.
string_date(S, date(Y,M,D,H,Mi)) :-
    split_string(S, "Tt ", "", [Day|Time]),
    split_string(Day, "-", "", [Ys, Ms, Ds]), maplist(number_string, [Y, M, D], [Ys, Ms, Ds]),
    (   Time = [T], split_string(T, ":", "", [Hs, Mis|_]) -> maplist(number_string, [H, Mi], [Hs, Mis])
    ;   H = 23, Mi = 59
    ).
word(S, A) :- string_lower(S, L), split_string(L, " ", " ", Parts), atomic_list_concat(Parts, '_', A).

% A capture can be named by its id ("v2") or by a date ("2026-10-03" -> the capture as of that date).
capture_ref(S, C) :- atom_string(C, S), capture(C, _, _), !.
capture_ref(S, C) :- string_date(S, D), as_of(D, C).

clip_json(Clip, _{id: Id, title: T, capture: Cs, date: Ds, start: S0, end: E0}) :-   % end = -1: to the end
    clip(Clip, C, S0, E0, T), capture_date(C, D), date_string(D, Ds), atom_string(Clip, Id), atom_string(C, Cs).
capture_json(C, _{capture: Cs, date: Ds}) :- capture_date(C, D), date_string(D, Ds), atom_string(C, Cs).
thing_event(Thing, Kind, C, J) :- capture_json(C, J0), atom_string(Thing, Ts), atom_string(Kind, Ks),
                                  J = J0.put(_{thing: Ts, change: Ks}).

% ---- questions ----------------------------------------------------------------------------------------------
answer(R, _{kind: "clips", clips: Js}) :- R.query == "search",
    maplist(word, R.words, Ws), search(Ws, Clips), maplist(clip_json, Clips, Js).
answer(R, _{kind: "clips", clips: Js}) :- R.query == "person",
    word(R.person, P), clips_of(P, Clips), maplist(clip_json, Clips, Js).
answer(R, _{kind: "events", events: Es}) :- R.query == "first_seen",
    word(R.thing, W), findall(J, ( known_thing(W, T), first_seen(T, C, _), thing_event(T, first_seen, C, J) ), Es).
answer(R, _{kind: "events", events: Es}) :- R.query == "last_seen",
    word(R.thing, W), findall(J, ( known_thing(W, T), last_seen(T, C, _), thing_event(T, last_seen, C, J) ), Es).
answer(R, _{kind: "events", events: Es}) :- R.query == "history",
    word(R.thing, W),
    findall(D-J, ( known_thing(W, T), change(T, K, C), capture_date(C, D), thing_event(T, K, C, J) ), L),
    msort(L, S), pairs_values(S, Es).
answer(R, _{kind: "events", events: Es}) :- R.query == "timeline",
    findall(D-J, ( change(T, K, C), K \== there_from_start, capture_date(C, D), thing_event(T, K, C, J) ), L),
    msort(L, S), pairs_values(S, Es).
answer(R, _{kind: "difference", from: F, to: To, added: As, removed: Rs}) :- R.query == "changes",
    capture_ref(R.from, C1), capture_ref(R.to, C2), capture_json(C1, F), capture_json(C2, To),
    findall(Ts, ( difference(C1, C2, added, T), atom_string(T, Ts) ), As),
    findall(Ts, ( difference(C1, C2, removed, T), atom_string(T, Ts) ), Rs).
answer(R, J) :- R.query == "as_of",
    capture_ref(R.date, C), capture_json(C, J0),
    findall(Ts, ( seen(C, T), atom_string(T, Ts) ), Things), clips_on(C, Clips), maplist(clip_json, Clips, Js),
    J = J0.put(_{kind: "snapshot", things: Things, clips: Js}).
