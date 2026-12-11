import tempfile
import unittest
from pathlib import Path

from src.image_files import list_image_names


class ImageFilesTests(unittest.TestCase):
    def test_lists_only_visible_image_files_sorted(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ['b.PNG', 'a.jpg', 'c.tiff', '.DS_Store', '._a.jpg', 'readme.txt', 'x.pkl']:
                (root / name).write_bytes(b'')
            (root / 'folder.png').mkdir()
            self.assertEqual(list_image_names(root), ['a.jpg', 'b.PNG', 'c.tiff'])


if __name__ == '__main__':
    unittest.main()
