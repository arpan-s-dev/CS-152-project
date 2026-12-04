/*  Unit tests for the memory rules.   Run:  swipl -g run_tests -t halt prolog/tests.pl   */
:- use_module(library(plunit)).
:- ensure_loaded(memories).

% A tiny place filmed three times.
setup_fixture :-
    retractall(capture(_,_,_)), retractall(seen(_,_)), retractall(clip(_,_,_,_,_)),
    retractall(clip_tag(_,_)), retractall(clip_person(_,_)),
    maplist(assertz, [
        capture(a, room, date(2026,1,10)), capture(b, room, date(2026,2,1)), capture(c, room, date(2026,3,5)),
        capture(z, other, date(2026,1,1)),
        seen(a, sofa), seen(a, black_wok),
        seen(b, sofa), seen(b, grey_wok),
        seen(c, black_wok),
        clip(k1, a, 0.0, 4.0, "Dinner with Alex"), clip_person(k1, alex), clip_tag(k1, black_wok),
        clip(k2, c, 1.0, 3.0, "Alex cooking again"), clip_person(k2, alex), clip_tag(k2, black_wok),
        clip(k3, b, 2.0, 6.0, "Birthday cake"), clip_tag(k3, cake) ]).

:- begin_tests(memories, [setup(setup_fixture)]).

test(order_of_dates) :- before(date(2025,12,31), date(2026,1,1)), \+ before(date(2026,2,1), date(2026,1,31)).
test(next_capture, [all(X-Y == [a-b, b-c])]) :- next_capture(X, Y).
test(next_capture_stays_in_place, [fail]) :- next_capture(z, _).
test(as_of_picks_latest_not_after) :- as_of(date(2026,2,20), C), C == b.
test(as_of_exact_day) :- as_of(date(2026,3,5), C), C == c.
test(first_seen) :- first_seen(black_wok, C, D), C == a, D == date(2026,1,10).
test(last_seen) :- last_seen(sofa, C, _), C == b.
test(word_names_both_woks, [all(T == [black_wok, grey_wok])]) :- known_thing(wok, T).
test(changes, [set(T-K-C == [black_wok-appeared-c, black_wok-disappeared-b, grey_wok-appeared-b,
                             grey_wok-disappeared-c, sofa-disappeared-c])]) :-
    change(T, K, C), K \== there_from_start.
test(history_in_date_order) :-
    history(black_wok, E), E == [event(there_from_start, a), event(disappeared, b), event(appeared, c)].
test(difference_any_two, [set(K-T == [added-black_wok, removed-grey_wok, removed-sofa])]) :- difference(b, c, K, T).
test(clips_of_person_in_date_order) :- clips_of(alex, Cs), Cs == [k1, k2].
test(search_needs_every_word) :- search([alex, cooking], Cs), Cs == [k2].
test(search_matches_title_case_insensitively) :- search([birthday], Cs), Cs == [k3].
test(search_matches_part_of_tag) :- search([wok], Cs), Cs == [k1, k2].
test(search_nothing) :- search([piano], Cs), Cs == [].

:- end_tests(memories).

% Several visits on the same day, ordered by time of day.
setup_same_day :-
    retractall(capture(_,_,_)), retractall(seen(_,_)),
    maplist(assertz, [
        capture(late, lounge, date(2026,11,18,21,20)), capture(early, lounge, date(2026,11,18,17,8)),
        capture(mid, lounge, date(2026,11,18,17,19)),
        seen(early, person_at_desk), seen(late, laptop_on_table) ]).

:- begin_tests(same_day, [setup(setup_same_day)]).

test(ordered_by_time_of_day, [all(X-Y == [early-mid, mid-late])]) :- next_capture(X, Y).
test(as_of_a_time) :- as_of(date(2026,11,18,18,0), C), C == mid.
test(first_visit) :- once(first_capture(C)), C == early.
test(same_day_changes, [set(T-K-C == [laptop_on_table-appeared-late, person_at_desk-disappeared-mid])]) :-
    change(T, K, C), K \== there_from_start.

:- end_tests(same_day).
