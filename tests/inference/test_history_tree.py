"""Tests for the history tree: numbering, children, parents and swapping sides."""

import itertools

import numpy as np
import pytest

from sdi.inference.history_tree import MAX_ROUNDS, HistoryTree


@pytest.mark.parametrize("n_rounds", [1, 2, 3, 4])
def test_levels_list_every_history_once_in_base4_order(n_rounds):
    tree = HistoryTree(n_rounds)
    for t in range(n_rounds + 1):
        expected = np.array(list(itertools.product(range(4), repeat=t))).reshape(
            4**t, t
        )
        np.testing.assert_array_equal(tree.joints[t], expected)
    assert tree.n_nodes == sum(4**t for t in range(n_rounds + 1))


def test_child_and_parent_are_inverse():
    tree = HistoryTree(3)
    for t in range(3):
        for i in range(tree.size(t)):
            for j in range(4):
                c = int(tree.child(i, j))
                assert int(tree.parent(c)) == i
                np.testing.assert_array_equal(
                    tree.joints[t + 1][c], np.append(tree.joints[t][i], j)
                )


def test_moves_and_last_joint():
    tree = HistoryTree(2)
    # History (CD, DC): own C then D; other D then C.
    i = int(tree.index_of(np.array([1, 2])))
    np.testing.assert_array_equal(tree.own_moves(2)[i], [0, 1])
    np.testing.assert_array_equal(tree.other_moves(2)[i], [1, 0])
    assert tree.last_joint(2)[i] == 2
    assert tree.last_joint(0).tolist() == [-1]


def test_swap_exchanges_sides_and_is_an_involution():
    tree = HistoryTree(3)
    for t in range(4):
        swap = tree.swap(t)
        np.testing.assert_array_equal(swap[swap], np.arange(tree.size(t)))
        np.testing.assert_array_equal(tree.own_moves(t)[swap], tree.other_moves(t))
        np.testing.assert_array_equal(tree.other_moves(t)[swap], tree.own_moves(t))


def test_swap_joint():
    assert HistoryTree.swap_joint(np.arange(4)).tolist() == [0, 2, 1, 3]


def test_index_of_batch_and_errors():
    tree = HistoryTree(3)
    joints = tree.joints[3]
    np.testing.assert_array_equal(tree.index_of(joints), np.arange(64))
    with pytest.raises(ValueError):
        tree.index_of(np.array([0, 4]))
    with pytest.raises(ValueError):
        tree.index_of(np.zeros(4, dtype=int))


@pytest.mark.parametrize("n_rounds", [0, MAX_ROUNDS + 1])
def test_rejects_bad_rounds(n_rounds):
    with pytest.raises(ValueError):
        HistoryTree(n_rounds)


def test_joints_are_read_only():
    tree = HistoryTree(2)
    with pytest.raises(ValueError):
        tree.joints[2][0, 0] = 3
