import unittest

from ep64_send_ab import validate_routes


def balanced_table(rank):
    """Build the six experts' return addresses independently from the token routing rule."""
    slots = [[] for _ in range(6)]
    for token in range(256):
        for k in range(6):
            route = token * 6 + k
            if route % 64 == rank:
                slots[(route // 64) % 6].append(k * 256 + token)
    table = []
    for expert_slots in slots:
        # Dispatch's incoming rows are concatenated by source rank.
        incoming = [(peer << 24) | slot for peer in range(64) for slot in expert_slots]
        table.extend(incoming[(i * 5) % len(incoming)] for i in range(256))
    return table


class SendRouteTests(unittest.TestCase):
    def test_frozen_destinations_across_ep64(self):
        for rank in range(64):
            validate_routes(balanced_table(rank), rank)

    def test_order_within_a_peer_can_vary(self):
        table = balanced_table(19)
        # Rows 0 and 103 map to incoming offsets 0 and 3 for the same peer/expert.
        table[0], table[103] = table[103], table[0]
        validate_routes(table, 19)

    def test_reject_incorrect_peer_slot_and_duplicate(self):
        table = balanced_table(0)
        for bad in (table[0] | 1 << 24, 6 * 256, 1, 1 << 30, -1, table[103]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_routes([bad, *table[1:]], 0)
        with self.assertRaises(ValueError):
            validate_routes(table[:-1], 0)


if __name__ == '__main__':
    unittest.main()
